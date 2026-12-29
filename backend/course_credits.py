"""MSU.AI lecture and teacher credits, keyed by notebook number."""
import re

# The official programme links each lecture to its lecturer. Photographs: msu.ai/team.
# Full names: msu.ai/teacharticles, msu.ai/nlp and the MSU Teach-in lecturer profiles.
LECTURERS = {
    "nemchenko": ("Немченко Виктор Андреевич", "tild3438-6562-4364-b239-393663336135/photo.jpg"),
    "antyufrieva": ("Антюфриева Любовь Александровна", "tild3537-3637-4630-b862-356635363865/photo.jpg"),
    "vasiliev": ("Васильев Артём Викторович", "tild3335-6137-4165-a365-643536373634/photo.jpg"),
    "belyakov": ("Беляков Никита Викторович", "tild3537-3739-4430-a465-393833343664/photo.jpg"),
    "ivchenko": ("Ивченко Александр Владимирович", "tild3637-3264-4637-b433-656634613636/photo.jpg"),
    "studenikina": ("Студеникина Ксения Андреевна", "tild3137-6533-4136-a335-653537393134/photo.jpeg"),
    "kolpinskiy": ("Колпинский Сергей Викторович", "tild3463-3934-4531-a361-343236336666/__3.jpg"),
}
PROGRAMME = {
    1: ("nemchenko", "introduction_to_ml"),
    2: ("antyufrieva", "linear_models"),
    3: ("vasiliev", "decision_trees_ensembles"),
    4: ("belyakov", "feature_engineering"),
    5: ("ivchenko", "neural_networks"),
    6: ("antyufrieva", "convolutional_neural_networks"),
    7: ("nemchenko", "how_to_train_nn"),
    8: ("nemchenko", "nn_architectures"),
    9: ("studenikina", "recurrent_neural_networks"),
    10: ("vasiliev", "transformers"),
    11: ("antyufrieva", "segmentation_detection"),
    12: ("kolpinskiy", "representation_learning_autoencoders"),
    13: ("belyakov", "generative_models"),
    14: ("nemchenko", "explainability"),
    15: ("antyufrieva", "reinforcement_learning"),
}


def lecture_pdf(notebook):
    number = int(notebook.name[1:3])
    return next(iter(sorted(notebook.parent.glob(f"L{number}[ _]*.pdf"))), None)


def credits(notebook):
    number = int(notebook.name[1:3])
    if number not in PROGRAMME:
        return {}
    key, slug = PROGRAMME[number]
    name, portrait = LECTURERS[key]
    pdf = lecture_pdf(notebook)
    version = re.search(r"(\d+\.\d+)\.pdf$", pdf.name, re.I) if pdf else None
    return dict(lecturer=dict(name=name, photo=f"/lecturers/{key}.jpg",
                              source=f"https://static.tildacdn.com/{portrait}"),
                original=f"https://msu.ai/{slug}", pdf=(version[1] if version else "PDF") if pdf else None)
