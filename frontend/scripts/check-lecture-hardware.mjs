import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { COLAB_HOME_URL, DATASPHERE_URL, manualNotebookPath, safeColabUrl } from '../src/cloudLinks.ts'
import { LECTURE_HARDWARE, READ_ONLY_HARDWARE, hardwareForLecture } from '../src/lectureHardware.ts'

const expected = {
  L01: [[2, 4, 0, 4], [4, 8, 0, 6], 'none'],
  L02: [[2, 4, 0, 4], [4, 8, 0, 6], 'none'],
  L03: [[4, 8, 0, 7], [8, 16, 0, 12], 'none'],
  L04: [[4, 8, 0, 7], [8, 16, 0, 14], 'none'],
  L05: [[4, 8, 0, 6], [8, 16, 0, 10], 'none'],
  L06: [[4, 8, 0, 7], [8, 16, 4, 12], 'optional'],
  L07: [[4, 8, 0, 7], [8, 16, 6, 12], 'optional'],
  L08: [[4, 8, 0, 7], [8, 16, 6, 12], 'optional'],
  L09: [[4, 8, 0, 7], [8, 16, 4, 12], 'optional'],
  L10: [[4, 16, 0, 15], [8, 32, 12, 25], 'recommended'],
  L11: [[8, 16, 0, 11], [8, 32, 12, 16], 'recommended'],
  L12: [[4, 8, 0, 6], [8, 16, 6, 11], 'optional'],
  L13: [[8, 16, 0, 12], [8, 32, 12, 20], 'recommended'],
  L14: [[4, 8, 0, 7], [8, 16, 6, 12], 'optional'],
  L15: [[2, 4, 0, 5], [4, 8, 0, 8], 'none'],
}

assert.deepEqual(READ_ONLY_HARDWARE.minimal, { cpu: 2, ram: 4, vram: 0, disk: 2 })
assert.deepEqual(READ_ONLY_HARDWARE.recommended, { cpu: 4, ram: 8, vram: 0, disk: 4 })
assert.deepEqual(Object.keys(LECTURE_HARDWARE), Object.keys(expected))
for (const [index, [id, [min, rec, gpuMode]]] of Object.entries(expected).entries()) {
  const item = hardwareForLecture(index)
  assert.equal(item.id, id)
  assert.deepEqual(item.minimal, { cpu: min[0], ram: min[1], vram: min[2], disk: min[3] }, id)
  assert.deepEqual(item.recommended, { cpu: rec[0], ram: rec[1], vram: rec[2], disk: rec[3] }, id)
  assert.equal(item.gpuMode, gpuMode, id)
  assert.ok(item.minimal.cpu <= item.recommended.cpu && item.minimal.ram <= item.recommended.ram, id)
  assert.ok(item.minimal.disk <= item.recommended.disk, id)
  assert.equal(item.minimal.vram, 0, id)
  if (gpuMode === 'none') assert.equal(item.recommended.vram, 0, id)
  assert.match(item.firstCpu, /№\d+/u, id)
  assert.match(item.heavy, /№\d+/u, id)
}
assert.equal(hardwareForLecture(15), undefined)
const serialized = JSON.stringify(LECTURE_HARDWARE)
for (const forbidden of ['локально отсутств', 'storage', 'trial', 'coverage', 'F:\\', 'C:\\', '/home/']) {
  assert.ok(!serialized.includes(forbidden), forbidden)
}
assert.match(LECTURE_HARDWARE.L06.heavy, /№289/u)
assert.match(LECTURE_HARDWARE.L06.heavy, /CIFAR-10 для torchvision готовится отдельно/u)
assert.match(LECTURE_HARDWARE.L06.note, /Наличие GPU само по себе не ускоряет №289/u)
assert.match(LECTURE_HARDWARE.L13.note, /ngpu=1/u)
assert.match(LECTURE_HARDWARE.L13.heavy, /№330/u)
assert.match(LECTURE_HARDWARE.L13.heavy, /мощный GPU рекомендован/u)

const manifest = JSON.parse(readFileSync(new URL('../../backend/course_manifest.json', import.meta.url), 'utf8'))
assert.equal(manifest.length, 15)
for (const row of manifest) assert.equal(safeColabUrl(row.colab_url_on_page), row.colab_url_on_page)
for (const bad of [
  undefined, '', 'http://colab.research.google.com/drive/abc', 'https://evil.example/drive/abc',
  'https://colab.research.google.com/drive/', 'https://colab.research.google.com/drive/abc?x=1',
  'https://colab.research.google.com/drive/abc#x', 'https://colab.research.google.com/drive/abc/def',
  'https://colab.research.google.com/drive/abc ', 'javascript:alert(1)',
]) assert.equal(safeColabUrl(bad), undefined, String(bad))
assert.equal(DATASPHERE_URL, 'https://datasphere.yandex.cloud/')
assert.equal(COLAB_HOME_URL, 'https://colab.research.google.com/')
assert.equal(manualNotebookPath('L06_CNN.ipynb', 'L06'), '..\\MSU\\L06_CNN.ipynb')
assert.equal(manualNotebookPath('C:\\Users\\x\\L06_CNN.ipynb', 'L06'), '..\\MSU\\L06_….ipynb')
assert.equal(manualNotebookPath('../L06_CNN.ipynb', 'L06'), '..\\MSU\\L06_….ipynb')
assert.equal(manualNotebookPath(undefined, 'L13'), '..\\MSU\\L13_….ipynb')
console.log('hardware/cloud: 15 lectures, values, cell refs, safety and DataSphere helpers OK')
