"""Stable Diffusion 1.5 и LoRA для U-Net. Загрузка строго из локальной копии."""
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch
from diffusers import DDPMScheduler, StableDiffusionPipeline
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import save
from torch.nn import functional as F

from .neural_files import atomic_save

ROOT = Path(__file__).resolve().parents[1]/"storage/weights/sd15"


def pipeline(device):
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(str(ROOT), variant="fp16", torch_dtype=dtype,
                                                  local_files_only=True, use_safetensors=True)
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_slicing()
    return pipe


@torch.inference_mode()
def generate(device, request, folder=None):
    pipe = pipeline(device)
    if folder:
        pipe.load_lora_weights(str(folder), weight_name="adapter.safetensors", adapter_name="personal",
                               local_files_only=True)
        pipe.set_adapters("personal", adapter_weights=request["strength"])
    pipe.to(device)
    result = pipe(prompt=request["prompt"], negative_prompt=request["negative"],
                  num_inference_steps=request["steps"], guidance_scale=request["guidance"],
                  width=request["size"], height=request["size"], num_images_per_prompt=request["count"],
                  generator=torch.Generator(device=device).manual_seed(request["seed"]))
    if any(result.nsfw_content_detected or []):
        raise ValueError("Фильтр Stable Diffusion отклонил результат. Измените описание.")
    return result.images


class LoRA:
    """Оптимизируем только низкоранговые добавки к матрицам внимания."""
    ddpm = False

    def __init__(self, cfg):
        self.cfg, self.device = cfg, cfg["device"]
        if self.device != "cuda":
            raise ValueError("Для дообучения LoRA выберите CUDA.")
        pipe = pipeline(self.device)
        self.scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
        self.net = pipe.unet.requires_grad_(False).to(self.device)
        self.vae = pipe.vae.requires_grad_(False).eval().to(self.device)
        self.text = pipe.text_encoder.requires_grad_(False).eval().to(self.device)
        self.tokenizer = pipe.tokenizer
        self.models = {"unet": self.net}
        self.net.add_adapter(LoraConfig(r=cfg["rank"], lora_alpha=cfg["rank"],
                                       target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
        self.params = [p for p in self.net.parameters() if p.requires_grad]
        for p in self.params:
            p.data = p.data.float()
        self.net.enable_gradient_checkpointing()
        self.optim = {"lora": torch.optim.AdamW(self.params, lr=cfg["rate"])}

    def weights(self):
        return {k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(self.net).items()}

    def restore(self, weights):
        set_peft_model_state_dict(self.net, weights)

    def export(self, folder, weights):
        state = convert_state_dict_to_diffusers(weights)
        encoded = save({"unet."+k:v.contiguous() for k,v in state.items()}, metadata={"format":"pt"})
        atomic_save(folder/"adapter.safetensors", lambda f:f.write(encoded))

    @torch.no_grad()
    def prepare(self, rows, root):
        from .image_worker import images
        texts, latents, labels = {}, [], []
        augment = self.cfg["flip"] and rows[0]["split"] == "train"
        for image, row in zip(images(self.cfg, rows, root), rows):
            prompt = self.cfg["caption"].replace("{class}", row["label"])
            if prompt not in texts:
                tokens = self.tokenizer(prompt, padding="max_length", truncation=True,
                                        max_length=self.tokenizer.model_max_length, return_tensors="pt")
                texts[prompt] = self.text(tokens.input_ids.to(self.device))[0]
            x = image[None].to(self.device, dtype=self.vae.dtype)/127.5-1
            if augment:
                x = torch.cat([x, x.flip(-1)])
            z = self.vae.encode(x).latent_dist.mode() * self.vae.config.scaling_factor
            latents.append(z.cpu())
            labels.append(texts[prompt])
        return latents, labels

    def loss(self, split, i, rng, train):
        pair = split[0][i]
        flip = train and len(pair)>1 and torch.rand(()).item()<.5
        x = pair[int(flip)][None].to(self.device)
        eps = torch.randn(x.shape, device=self.device, dtype=x.dtype, generator=rng)
        t = torch.randint(self.scheduler.config.num_train_timesteps, (1,), device=self.device, generator=rng)
        noisy = self.scheduler.add_noise(x, eps, t)
        with torch.autocast("cuda", dtype=torch.float16):
            prediction = self.net(noisy, t, encoder_hidden_states=split[1][i]).sample
        return F.mse_loss(prediction.float(), eps.float())

    def epoch(self, train, step):
        torch.manual_seed(self.cfg["seed"]+step)
        self.net.train()
        total = 0.
        for i in torch.randperm(len(train[0])).tolist():
            self.optim["lora"].zero_grad(set_to_none=True)
            loss = self.loss(train, i, None, True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.params, 1., error_if_nonfinite=True)
            self.optim["lora"].step()
            total += loss.item()
        return dict(epoch=step, loss=total/len(train[0]))

    @torch.inference_mode()
    def score(self, split, test):
        self.net.eval()
        rng = torch.Generator(device=self.device).manual_seed(1702 if test else 1701)
        return sum(self.loss(split,i,rng,False).item() for i in range(len(split[0])))/len(split[0])
