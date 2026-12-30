export const DATASPHERE_URL = 'https://datasphere.yandex.cloud/'
export const COLAB_HOME_URL = 'https://colab.research.google.com/'

const COLAB_PREFIX = 'https://colab.research.google.com/drive/'
const COLAB_ID = /^[A-Za-z0-9_-]+$/

export function safeColabUrl(value: unknown): string | undefined {
  if (typeof value !== 'string' || value.length > 512 || value !== value.trim()) return
  if (!value.startsWith(COLAB_PREFIX)) return
  return COLAB_ID.test(value.slice(COLAB_PREFIX.length)) ? value : undefined
}

export function manualNotebookPath(name: unknown, lectureCode: string): string {
  if (
    typeof name === 'string' &&
    name.startsWith(`${lectureCode}_`) &&
    name.endsWith('.ipynb') &&
    name.length > lectureCode.length + 7 &&
    !/[\\/]/.test(name)
  ) {
    return `..\\MSU\\${name}`
  }
  return `..\\MSU\\${lectureCode}_….ipynb`
}
