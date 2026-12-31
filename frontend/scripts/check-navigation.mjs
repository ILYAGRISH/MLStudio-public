#!/usr/bin/env node
// NAV-01/NAV-02 isolated navigation regression check.
//
// Stand: deterministic in-memory API fixtures + Vite dev server on a free local
// port + headless Chrome/Chromium via raw CDP. No dependencies are added, no real
// backend/storage/user profile is touched.
//
// Run: node scripts/check-navigation.mjs
//      npm run check:navigation
// Options:
//   --port <n>        first Vite port to try (default 18783; never 18765)
//   --chrome <path>   explicit Chrome/Chromium executable
//   --json-out <file> write machine-readable results (for baselines)
//   --skip-mobile     skip the 390x844 narrow viewport scenario
//   --verbose         print dev-server/pass details

import http from 'node:http'
import net from 'node:net'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { spawn, spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { createServer as createViteServer } from 'vite'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const FRONTEND = path.resolve(__dirname, '..')
const ROOT = path.resolve(FRONTEND, '..')

const argv = process.argv.slice(2)
const opts = { port: 18783, chrome: '', jsonOut: '', skipMobile: false, verbose: false }
for (let i = 0; i < argv.length; i++) {
  const arg = argv[i]
  if (arg === '--port') opts.port = Number(argv[++i])
  else if (arg === '--chrome') opts.chrome = argv[++i]
  else if (arg === '--json-out') opts.jsonOut = argv[++i]
  else if (arg === '--only') opts.only = argv[++i]
  else if (arg === '--skip-mobile') opts.skipMobile = true
  else if (arg === '--verbose') opts.verbose = true
  else if (arg === '--help' || arg === '-h') {
    console.log(
      'Usage: node scripts/check-navigation.mjs [--port 18783] [--chrome PATH] [--json-out FILE] [--only SUBSTRING] [--skip-mobile] [--verbose]',
    )
    process.exit(0)
  } else {
    console.error(`Unknown option: ${arg}`)
    process.exit(2)
  }
}

// ---------------------------------------------------------------------------
// Deterministic, anonymized API fixtures
// ---------------------------------------------------------------------------

const IDS = {
  classic: '11111111111111111111111111111111',
  singleIris: '22222222222222222222222222222222',
  singleOrders: '33333333333333333333333333333333',
  comparison: '44444444444444444444444444444444',
  tuning: '55555555555555555555555555555555',
  missingDataset: '66666666666666666666666666666666',
  errorReport: '77777777777777777777777777777777',
  unknown: 'deadbeefdeadbeefdeadbeefdeadbeef',
}

const RUN_IDS = {
  classic: 'a1111111111111111111111111111111',
  singleIris: 'a2222222222222222222222222222222',
  singleOrders: 'a3333333333333333333333333333333',
  comparison: 'a4444444444444444444444444444444',
  tuning: 'a5555555555555555555555555555555',
  missingDataset: 'a6666666666666666666666666666666',
  errorReport: 'a7777777777777777777777777777777',
}

// Isolated neural / LoRA / CartPole run fixtures. Distinct first 8 chars make
// exact-run selection observable from the selected run UI.
const CNN_NEW_ID = '1a2b3c4d5e6f708192a3b4c5d6e7f801'
const CNN_OLD_ID = '9f8e7d6c5b4a39281706f5e4d3c2b1a0'
const LORA_NEW_ID = '2a2b3c4d5e6f708192a3b4c5d6e7f802'
const LORA_OLD_ID = '8e7d6c5b4a39281706f5e4d3c2b1a0f9'
const CART_NEW_ID = '3a2b3c4d5e6f708192a3b4c5d6e7f803'
const CART_OLD_ID = '7d6c5b4a39281706f5e4d3c2b1a0f9e8'
const MISSING_RUN_ID = 'missing-run-id'
const IMAGE_DATASET_ID = 'images-ffffffffffffffffffffffffffffffff'

const CLIENTS_ID = 'a1b2c3d4e5f60718293a4b5c6d7e8f90.csv'
const ORDERS_ID = 'b2c3d4e5f60718293a4b5c6d7e8f90a1.csv'
const MISSING_DATASET_ID = 'removed_table.csv'
const UNKNOWN_DATASET_ID = 'no_such_table.csv'
const TASK_TABLE_ID = 'd4e5f60718293a4b5c6d7e8f90a1b2c3.csv'
const TASK_COPY_TABLE_ID = 'e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0.csv'
const UNAVAILABLE_TASK_ID = 'ca111111111111111111111111111111'
const MISSING_TASK_ID = 'deafbeefdeafbeefdeafbeefdeafbeef'

const DATASETS = [
  {
    id: 'wine',
    name: 'Wine demo',
    rows: 60,
    columns: ['feature_a', 'feature_b', 'label_wine'],
    numeric: ['feature_a', 'feature_b'],
    targets: ['label_wine'],
    target: 'label_wine',
    axes: ['feature_a', 'feature_b'],
    counts: [60, 60, 3],
    missing: [0, 0, 0],
    preview: [
      [1.2, 3.4, 'alpha'],
      [2.1, 2.8, 'beta'],
      [0.9, 4.1, 'gamma'],
    ],
  },
  {
    id: 'iris',
    name: 'Iris demo',
    rows: 90,
    columns: ['sepal_len', 'sepal_wid', 'petal_len', 'petal_wid', 'species_iris'],
    numeric: ['sepal_len', 'sepal_wid', 'petal_len', 'petal_wid'],
    targets: ['species_iris'],
    target: 'species_iris',
    axes: ['sepal_len', 'sepal_wid'],
    counts: [90, 90, 90, 90, 3],
    missing: [0, 0, 0, 0, 0],
    preview: [
      [5.1, 3.5, 1.4, 0.2, 'setosa'],
      [6.2, 2.8, 4.8, 1.8, 'versicolor'],
      [6.9, 3.1, 5.6, 2.1, 'virginica'],
    ],
  },
  {
    id: 'students',
    name: 'Students demo',
    rows: 25,
    columns: ['Hours', 'Scores'],
    numeric: ['Hours', 'Scores'],
    targets: [],
    target: '',
    axes: ['Hours', 'Scores'],
    counts: [25, 25],
    missing: [0, 0],
    preview: [
      [1.5, 34],
      [3.0, 58],
      [5.0, 81],
    ],
  },
  {
    id: CLIENTS_ID,
    name: 'clients_demo.csv',
    rows: 120,
    columns: ['visits', 'spend', 'plan', 'churn_clients'],
    numeric: ['visits', 'spend'],
    targets: ['churn_clients'],
    target: 'churn_clients',
    axes: ['visits', 'spend'],
    counts: [120, 120, 3, 2],
    missing: [0, 0, 1, 0],
    preview: [
      [4, 120.5, 'basic', 'no'],
      [9, 410.0, 'pro', 'yes'],
      [2, 55.0, 'basic', 'no'],
    ],
  },
  {
    id: ORDERS_ID,
    name: 'orders_demo.csv',
    rows: 80,
    columns: ['qty', 'price', 'region', 'repeat_orders', 'amount_orders'],
    numeric: ['qty', 'price', 'amount_orders'],
    targets: ['repeat_orders', 'amount_orders'],
    target: 'repeat_orders',
    axes: ['qty', 'price'],
    counts: [80, 80, 4, 2, 80],
    missing: [0, 0, 0, 0, 0],
    preview: [
      [2, 15.0, 'north', 'yes', 30.0],
      [5, 8.5, 'south', 'no', 42.5],
      [1, 99.0, 'west', 'yes', 99.0],
    ],
  },
  {
    id: TASK_TABLE_ID,
    name: 'lapsed_clients.csv',
    rows: 40,
    columns: ['tenure', 'spend', 'plan', 'churn_task'],
    numeric: ['tenure', 'spend'],
    targets: ['churn_task'],
    target: 'churn_task',
    axes: ['tenure', 'spend'],
    counts: [40, 40, 3, 2],
    missing: [0, 0, 0, 0],
    preview: [
      [6, 120.5, 'basic', 'no'],
      [24, 410.0, 'pro', 'yes'],
      [2, 55.0, 'basic', 'no'],
    ],
    available: false,
    created_at: '2026-01-15T10:00:00.000Z',
    size_bytes: 2048,
  },
  {
    id: TASK_COPY_TABLE_ID,
    name: 'clients_2027.csv',
    rows: 55,
    columns: ['tenure', 'spend', 'plan', 'churn_task'],
    numeric: ['tenure', 'spend'],
    targets: ['churn_task'],
    target: 'churn_task',
    axes: ['tenure', 'spend'],
    counts: [55, 55, 4, 2],
    missing: [0, 0, 0, 0],
    preview: [
      [12, 150.0, 'basic', 'no'],
      [31, 520.0, 'pro', 'yes'],
      [3, 70.0, 'basic', 'no'],
    ],
    available: true,
    created_at: '2026-02-01T10:00:00.000Z',
    size_bytes: 3072,
  },
]

const CLASSIC_CONFIG = {
  algorithm: 'knn',
  dataset: 'wine',
  x: 'feature_a',
  y: 'feature_b',
  target: 'label_wine',
  k: 7,
  metric: 'euclidean',
  scale: true,
  test: 20,
  depth: 3,
  leaf: 1,
  criterion: 'gini',
  rate: 0.1,
  steps: 25,
}

function tableConfig(overrides) {
  return {
    version: 2,
    algorithm: 'table',
    task: 'classification',
    dataset: 'iris',
    target: 'species_iris',
    features: ['sepal_len', 'sepal_wid', 'petal_len', 'petal_wid'],
    categorical: [],
    impute: 'median',
    category_impute: 'most_frequent',
    scale: true,
    estimator: 'tree',
    comparison: null,
    tuning: null,
    depth: 4,
    test: 20,
    seed: 42,
    ...overrides,
  }
}

const CLASS_SCORES = { accuracy: 0.84, f1: 0.83, correct: 42, total: 50, train_accuracy: 0.93 }
const REG_SCORES = { r2: 0.72, mae: 16.4, rmse: 20.1, total: 16 }

const SAVED = [
  {
    id: IDS.classic,
    date: '2026-01-05T10:00:00.000Z',
    config: CLASSIC_CONFIG,
    scores: CLASS_SCORES,
  },
  {
    id: IDS.singleIris,
    date: '2026-01-06T10:00:00.000Z',
    config: tableConfig({}),
    scores: { accuracy: 0.86, f1: 0.85, correct: 43, total: 50, train_accuracy: 0.94 },
  },
  {
    id: IDS.singleOrders,
    date: '2026-01-07T10:00:00.000Z',
    config: tableConfig({
      dataset: ORDERS_ID,
      target: 'repeat_orders',
      features: ['qty', 'price', 'region'],
      categorical: ['region'],
      estimator: 'forest',
      depth: 5,
    }),
    scores: { accuracy: 0.77, f1: 0.75, correct: 31, total: 40, train_accuracy: 0.9 },
  },
  {
    id: IDS.comparison,
    date: '2026-01-08T10:00:00.000Z',
    config: tableConfig({
      dataset: CLIENTS_ID,
      target: 'churn_clients',
      features: ['visits', 'spend', 'plan'],
      categorical: ['plan'],
      estimator: 'forest',
      comparison: { metric: 'f1', folds: 5 },
    }),
    scores: { accuracy: 0.81, f1: 0.8, correct: 41, total: 50, train_accuracy: 0.9 },
  },
  {
    id: IDS.tuning,
    date: '2026-01-09T10:00:00.000Z',
    config: tableConfig({
      task: 'regression',
      dataset: ORDERS_ID,
      target: 'amount_orders',
      features: ['qty', 'price', 'region'],
      categorical: ['region'],
      estimator: 'forest',
      tuning: { metric: 'mae', folds: 3, method: 'optuna', trials: 10, timeout: 120 },
      depth: 5,
    }),
    scores: REG_SCORES,
  },
  {
    id: IDS.missingDataset,
    date: '2026-01-10T10:00:00.000Z',
    config: tableConfig({
      dataset: MISSING_DATASET_ID,
      target: 'gone_target',
      features: ['gone_a', 'gone_b'],
      estimator: 'tree',
    }),
    scores: { accuracy: 0.7, f1: 0.68, correct: 28, total: 40, train_accuracy: 0.8 },
  },
  {
    id: IDS.errorReport,
    date: '2026-01-11T10:00:00.000Z',
    config: tableConfig({
      dataset: CLIENTS_ID,
      target: 'error_clients',
      features: ['visits', 'spend', 'plan'],
      categorical: ['plan'],
      comparison: { metric: 'accuracy', folds: 3 },
    }),
    scores: { accuracy: 0.79, f1: 0.78, correct: 39, total: 50, train_accuracy: 0.9 },
  },
]

for (const model of SAVED) {
  const key = Object.keys(IDS).find((name) => IDS[name] === model.id)
  if (!key || !RUN_IDS[key]) continue
  model.run_id = RUN_IDS[key]
  model.has_report = ['comparison', 'tuning', 'errorReport'].includes(key)
  model.available = key !== 'missingDataset'
}

const CNN_RUNS = [
  {
    id: CNN_NEW_ID,
    created: '2026-02-02T10:00:00.000Z',
    config: {
      architecture: 'cnn',
      epochs: 2,
      hidden: 64,
      rate: 0.05,
      batch: 128,
      seed: 42,
      device: 'cpu',
      limit: 50000,
    },
    status: 'done',
    error: '',
    checkpoint: true,
    result: {
      device: 'cpu',
      history: [
        { epoch: 1, train_loss: 0.41, val_loss: 0.22, train_accuracy: 0.88, val_accuracy: 0.9, seconds: 1.0 },
        { epoch: 2, train_loss: 0.18, val_loss: 0.14, train_accuracy: 0.95, val_accuracy: 0.93, seconds: 1.0 },
      ],
      samples: [],
      test: { accuracy: 0.91, loss: 0.15, total: 10000 },
    },
  },
  {
    id: CNN_OLD_ID,
    created: '2026-01-20T09:00:00.000Z',
    config: {
      architecture: 'cnn',
      epochs: 4,
      hidden: 32,
      rate: 0.01,
      batch: 64,
      seed: 7,
      device: 'cpu',
      limit: 10000,
    },
    status: 'done',
    error: '',
    checkpoint: true,
    result: {
      device: 'cpu',
      history: [
        { epoch: 1, train_loss: 0.6, val_loss: 0.45, train_accuracy: 0.74, val_accuracy: 0.77, seconds: 1.0 },
        { epoch: 2, train_loss: 0.42, val_loss: 0.34, train_accuracy: 0.82, val_accuracy: 0.83, seconds: 1.0 },
        { epoch: 3, train_loss: 0.31, val_loss: 0.27, train_accuracy: 0.87, val_accuracy: 0.86, seconds: 1.0 },
        { epoch: 4, train_loss: 0.24, val_loss: 0.22, train_accuracy: 0.9, val_accuracy: 0.88, seconds: 1.0 },
      ],
      samples: [],
      test: { accuracy: 0.77, loss: 0.31, total: 10000 },
    },
  },
]

function loraRun(id, created, seed, title, accuracy) {
  return {
    id,
    created,
    config: {
      variant: 'lora',
      dataset: IMAGE_DATASET_ID,
      size: 512,
      channels: 3,
      steps: 100,
      flip: false,
      spectral: true,
      seed,
      beta: 0.001,
      batch: 32,
      epochs: 1,
      rate: 0.0001,
      device: 'cuda',
      caption: 'a demo {class}',
      rank: 4,
    },
    status: 'done',
    error: '',
    checkpoint: true,
    result: {
      history: [
        { epoch: 1, loss: 0.3, validation: 0.2 },
        { epoch: 2, loss: 0.2, validation: 0.15 },
      ],
      title,
      classes: ['alpha', 'beta'],
      best_epoch: 2,
      validation: 0.15,
      test: { score: accuracy },
      preview: [],
      params: 1024,
      device: 'cuda',
    },
  }
}

const LORA_RUNS = [
  loraRun(LORA_NEW_ID, '2026-02-03T10:00:00.000Z', 99, 'LoRA demo new', 0.12),
  loraRun(LORA_OLD_ID, '2026-01-21T09:00:00.000Z', 11, 'LoRA demo old', 0.09),
]

function cartRun(id, created, algorithm, episodes, seed, bestScore, bestEpisode) {
  return {
    id,
    created,
    status: 'done',
    error: '',
    checkpoint: true,
    config: { algorithm, episodes, seed, device: 'cpu' },
    result: {
      history: [
        { episode: 1, reward: 12, mean: 12 },
        { episode: 2, reward: bestScore, mean: bestScore / 2, evaluation: bestScore / 2 },
      ],
      best_score: bestScore,
      best_episode: bestEpisode,
      device: 'cpu',
    },
  }
}

const CART_RUNS = [
  cartRun(CART_NEW_ID, '2026-02-04T10:00:00.000Z', 'dqn', 120, 42, 180.5, 2),
  cartRun(CART_OLD_ID, '2026-01-22T09:00:00.000Z', 'cem', 25, 7, 77.7, 5),
]

const IMAGE_DATASET_FIXTURE = {
  id: IMAGE_DATASET_ID,
  title: 'Демо-набор изображений',
  rows: 12,
  duplicates: 0,
  classes: ['alpha', 'beta'],
  counts: [6, 6],
  splits: { train: 8, validation: 2, test: 2 },
}

const NEURAL_STATE_FIXTURE = { ready: true, reason: '', busy: null, runs: CNN_RUNS }
const IMAGES_STATE_FIXTURE = {
  ready: true,
  sd: true,
  reason: '',
  busy: null,
  datasets: [IMAGE_DATASET_FIXTURE],
  runs: LORA_RUNS,
}
const CARTPOLE_STATE_FIXTURE = { ready: true, reason: '', busy: null, runs: CART_RUNS }

const RUN_SELECTION_FIXTURES = [
  { key: 'cnn', route: '#lab/l06/cnn', oldId: CNN_OLD_ID, newId: CNN_NEW_ID, oldMarker: /Seed:\s*7|4\s*эп/i, api: '/api/neural' },
  { key: 'lora', route: '#lab/l13/images', oldId: LORA_OLD_ID, newId: LORA_NEW_ID, oldMarker: /seed\s*11/i, api: '/api/images' },
  { key: 'cartpole', route: '#lab/l15/cartpole', oldId: CART_OLD_ID, newId: CART_NEW_ID, oldMarker: /CEM/i, api: '/api/reinforcement/cartpole' },
]

const MARKERS = {
  comparisonImportance: 'spend_comparison_marker',
  tuningPreview: 'tuning-marker-7731',
  errorDetail: 'Не удалось прочитать отчёт: демонстрационная ошибка хранилища.',
  noReport: 'Полный отчёт для этой записи не сохранялся.',
}

const COMPARISON_REPORT = {
  scores: { accuracy: 0.81, f1: 0.8, correct: 41, total: 50, train_accuracy: 0.9 },
  train: 70,
  used: 120,
  excluded: 0,
  dimension: 3,
  preview: [{ row: 1, actual: 'no', prediction: 'no' }],
  code: '# synthetic comparison report (offline fixture)',
  run_id: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
  comparison: {
    winner: 'forest',
    ranking: [
      {
        estimator: 'forest',
        mean: 0.82,
        std: 0.02,
        values: [0.8, 0.81, 0.83, 0.82, 0.84],
        seconds: 0.2,
        params: { 'model__max_depth': 4 },
      },
      {
        estimator: 'tree',
        mean: 0.78,
        std: 0.03,
        values: [0.76, 0.79, 0.8, 0.77, 0.78],
        seconds: 0.1,
        params: {},
      },
      {
        estimator: 'linear',
        mean: 0.74,
        std: 0.02,
        values: [0.72, 0.75, 0.74, 0.76, 0.73],
        seconds: 0.05,
        params: {},
      },
      {
        estimator: 'baseline',
        mean: 0.55,
        std: 0.01,
        values: [0.54, 0.56, 0.55, 0.55, 0.54],
        seconds: 0.01,
        params: {},
      },
    ],
    importance: [
      { name: MARKERS.comparisonImportance, value: 0.31, std: 0.02 },
      { name: 'visits', value: 0.22, std: 0.01 },
    ],
    sample: 20,
    seconds: 0.4,
    versions: { python: 'fixture' },
    data_hash: 'comparison-hash-demo',
  },
}

const TUNING_REPORT = {
  scores: REG_SCORES,
  train: 64,
  used: 80,
  excluded: 0,
  dimension: 3,
  preview: [
    { row: 1, actual: MARKERS.tuningPreview, prediction: 31.2 },
    { row: 2, actual: 42, prediction: 40.5 },
  ],
  code: '# synthetic tuning report (offline fixture)',
  run_id: 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
  tuning: {
    selected: 1,
    trials: [
      { mean: 18.2, std: 1.3, seconds: 0.2, params: { 'model__max_depth': 3 }, values: [18, 19, 17.6] },
      { mean: 16.4, std: 1.1, seconds: 0.3, params: { 'model__max_depth': 5 }, values: [16, 17, 16.2] },
      { mean: 17.1, std: 1.2, seconds: 0.25, params: { 'model__max_depth': 7 }, values: [17, 17.2, 17.1] },
    ],
    seconds: 1.2,
    versions: { python: 'fixture' },
    data_hash: 'tuning-hash-demo',
  },
}

const STUDIO = {
  datasets: DATASETS,
  saved: SAVED,
  python: '3.12.0-fixture',
}

const SAVED_SPECS = [
  {
    key: 'classic',
    id: IDS.classic,
    label: 'classic k-NN record',
    marker: 'label_wine',
    expectReport: false,
  },
  {
    key: 'singleIris',
    id: IDS.singleIris,
    label: 'single table (iris)',
    marker: 'species_iris',
    expectReport: false,
  },
  {
    key: 'singleOrders',
    id: IDS.singleOrders,
    label: 'single table (orders, second table)',
    marker: 'repeat_orders',
    expectReport: false,
  },
  {
    key: 'comparison',
    id: IDS.comparison,
    label: 'comparison report',
    marker: MARKERS.comparisonImportance,
    expectReport: true,
  },
  {
    key: 'tuning',
    id: IDS.tuning,
    label: 'tuning report',
    marker: MARKERS.tuningPreview,
    expectReport: true,
  },
  {
    key: 'missingDataset',
    id: IDS.missingDataset,
    label: 'record without its dataset',
    marker: MISSING_DATASET_ID,
    expectReport: false,
  },
  {
    key: 'errorReport',
    id: IDS.errorReport,
    label: 'record with failing report',
    marker: null,
    expectReport: true,
  },
]

const AVAILABLE_DATASET_IDS = new Set(DATASETS.map((d) => d.id))

const TASKS = [
  {
    id: UNAVAILABLE_TASK_ID,
    name: 'Отток клиентов · декабрь',
    config: tableConfig({
      dataset: TASK_TABLE_ID,
      target: 'churn_task',
      features: ['tenure', 'spend', 'plan'],
      categorical: ['plan'],
      estimator: 'tree',
      depth: 4,
      test: 20,
      seed: 42,
    }),
    modes: {},
    revision: 3,
    created_at: '2026-02-02T10:00:00.000Z',
    updated_at: '2026-02-03T11:00:00.000Z',
  },
]

// ---------------------------------------------------------------------------
// Deterministic API stub (never touches real storage or worker)
// ---------------------------------------------------------------------------

function gridFixture() {
  let s = ''
  for (let i = 0; i < 36 * 22; i++) s += i % 3 === 0 ? '0' : i % 3 === 1 ? '1' : '2'
  return s
}

function classicResult(config) {
  const regression = config.algorithm === 'linear' || config.algorithm === 'gd'
  if (regression) {
    return {
      kind: 'regression',
      points: [
        [1, 2.1, 0],
        [2, 4.2, 0],
        [3, 5.8, 0],
        [4, 5.9, 1],
        [5, 8.1, 1],
      ],
      used: config.dataset === 'students' ? 25 : 90,
      code: '# synthetic classic regression result',
      scores: { r2: 0.88, mae: 0.4, rmse: 0.55, total: 5 },
      slope: 0.9,
      bias: 0.8,
      history: config.algorithm === 'gd' ? [[0, 0.5, 1.5], [1, 0.8, 1.0]] : [],
    }
  }
  return {
    kind: 'classification',
    points: [
      [1.2, 3.4, 0],
      [2.1, 2.8, 0],
      [3.0, 4.1, 1],
      [4.2, 2.2, 1],
      [5.0, 3.8, 2],
      [5.5, 2.9, 2],
    ],
    used: 90,
    code: '# synthetic classic classification result',
    scores: { accuracy: 0.86, f1: 0.85, correct: 43, total: 50, train_accuracy: 0.94 },
    nodes: config.algorithm === 'tree' ? [{ axis: 0, cut: 3, left: -1, right: -1, count: 90, winner: 1 }] : [],
    matrix: [[15, 2], [3, 14]],
    labels: ['0', '1'],
    bounds: [[0, 0], [10, 10]],
    grid: gridFixture(),
    width: 36,
  }
}

function tableScores(config) {
  return config.task === 'regression' ? REG_SCORES : CLASS_SCORES
}

function tableReport(config, runId = 'cccccccccccccccccccccccccccccccc') {
  const comparison = Boolean(config.comparison)
  const scores = tableScores(config)
  const report = {
    scores,
    code: `# synthetic table report for ${config.dataset}`,
    train: config.task === 'regression' ? 64 : 70,
    used: config.dataset === 'iris' ? 90 : 120,
    excluded: 0,
    dimension: config.features.length,
    preview:
      config.task === 'regression'
        ? [{ row: 1, actual: 30, prediction: 28.5 }]
        : [{ row: 1, actual: 'no', prediction: 'no' }],
    run_id: runId,
  }
  if (comparison) {
    const copy = JSON.parse(JSON.stringify(COMPARISON_REPORT))
    copy.scores = scores
    copy.run_id = report.run_id
    copy.preview = report.preview
    report.comparison = copy.comparison
  }
  return report
}

const SOURCE_OF_MODEL = {
  classic: 'classic',
  singleIris: 'single',
  singleOrders: 'single',
  comparison: 'comparison',
  tuning: 'tuning',
  missingDataset: 'single',
  errorReport: 'comparison',
}

function fixtureAlgorithmTitle(model) {
  const cfg = model.config
  if (cfg.algorithm === 'table') {
    return (
      {
        tree: 'Дерево решений',
        forest: 'Случайный лес',
        boost: 'Градиентный буст',
        baseline: cfg.task === 'classification' ? 'Частый класс' : 'Среднее значение',
        linear: cfg.task === 'classification' ? 'Логистическая регрессия' : 'Линейная регрессия',
      }[cfg.estimator] ?? cfg.estimator
    )
  }
  return (
    {
      knn: 'Метод k-ближайших соседей',
      tree: 'Дерево решений',
      linear: 'Линейная регрессия',
      gd: 'Градиентный спуск',
    }[cfg.algorithm] ?? cfg.algorithm
  )
}

function experimentEntryForModel(model) {
  const cfg = model.config
  const table = cfg.algorithm === 'table'
  const key = Object.keys(IDS).find((name) => IDS[name] === model.id) ?? model.id
  const datasetName = DATASETS.find((d) => d.id === cfg.dataset)?.name ?? cfg.dataset
  const algorithmTitle = fixtureAlgorithmTitle(model)
  const params = cfg.algorithm === 'knn' ? `, k = ${cfg.k}` : cfg.algorithm === 'tree' ? `, глубина ${cfg.depth}` : ''
  const classifier = 'accuracy' in model.scores
  const metric = classifier
    ? { label: 'F1 macro', value: model.scores.f1, sample: 'тест' }
    : { label: 'MAE', value: model.scores.mae, sample: 'тест' }
  return {
    source: SOURCE_OF_MODEL[key] ?? (table ? 'single' : 'classic'),
    id: model.id,
    date: model.date,
    status: model.available === false ? 'unknown' : 'complete',
    title: `${datasetName} · ${algorithmTitle}${params}`,
    tool: table ? 'practice' : `lab/${cfg.algorithm}`,
    href: `#practice/saved/${encodeURIComponent(model.id)}`,
    dataset: cfg.dataset,
    method: table ? `${cfg.task} ${cfg.estimator}` : `${cfg.algorithm} ${algorithmTitle}`,
    target: cfg.target,
    metric,
    model_ids: [model.id],
    available: model.available !== false,
  }
}

function labExperimentEntries() {
  const items = []
  for (const run of CNN_RUNS) {
    items.push({
      source: 'neural',
      id: run.id,
      date: run.created,
      status: 'complete',
      title: `CNN · MNIST · seed ${run.config.seed}`,
      tool: 'lab/l06/cnn',
      href: `#lab/l06/cnn?run=${encodeURIComponent(run.id)}`,
      dataset: 'mnist',
      method: `cnn ${run.config.hidden} ${run.config.epochs}`,
      model_ids: [],
      available: true,
    })
  }
  for (const run of LORA_RUNS) {
    items.push({
      source: 'neural',
      id: run.id,
      date: run.created,
      status: 'complete',
      title: `LoRA · демо-набор · seed ${run.config.seed}`,
      tool: 'lab/l13/images',
      href: `#lab/l13/images?run=${encodeURIComponent(run.id)}`,
      dataset: IMAGE_DATASET_ID,
      method: 'lora',
      model_ids: [],
      available: true,
    })
  }
  for (const run of CART_RUNS) {
    items.push({
      source: 'neural',
      id: run.id,
      date: run.created,
      status: 'complete',
      title: `CartPole · ${String(run.config.algorithm).toUpperCase()} · seed ${run.config.seed}`,
      tool: 'lab/l15/cartpole',
      href: `#lab/l15/cartpole?run=${encodeURIComponent(run.id)}`,
      dataset: '',
      method: `cartpole ${run.config.algorithm}`,
      model_ids: [],
      available: true,
    })
  }
  return items
}

function buildExperimentsPayload() {
  return { items: [...SAVED.map(experimentEntryForModel), ...labExperimentEntries()], warnings: [] }
}

const TINY_PNG = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=',
  'base64',
)

async function startApiStub() {
  let seq = 0
  const log = []
  const experimentsPayload = buildExperimentsPayload()
  const experimentEntries = new Map(
    experimentsPayload.items.map((item) => [`${item.source}/${item.id}`, item]),
  )
  const modelById = new Map(SAVED.map((model) => [model.id, model]))
  const runs = new Map()
  let dynamicRunCounter = 0
  const nextRunId = () => 'd' + String(++dynamicRunCounter).padStart(31, '0')
  const tasks = new Map(TASKS.map((task) => [task.id, task]))
  let nextTaskCounter = 0
  const nextTaskId = () => 'cb' + String(++nextTaskCounter).padStart(30, '0')
  let trainHold = null
  const armTrainHold = () => {
    let markStarted
    let releaseGate
    const started = new Promise((resolve) => {
      markStarted = resolve
    })
    const gate = new Promise((resolve) => {
      releaseGate = resolve
    })
    trainHold = { markStarted, gate }
    return {
      started,
      release: () => releaseGate(),
    }
  }
  const seedRun = (runId, config, report) => runs.set(runId, { config, report })
  seedRun(RUN_IDS.classic, CLASSIC_CONFIG, { ...classicResult(CLASSIC_CONFIG), run_id: RUN_IDS.classic })
  for (const key of ['singleIris', 'singleOrders', 'missingDataset']) {
    const model = modelById.get(IDS[key])
    seedRun(RUN_IDS[key], model.config, tableReport(model.config, RUN_IDS[key]))
  }
  seedRun(RUN_IDS.comparison, modelById.get(IDS.comparison).config, {
    ...COMPARISON_REPORT,
    run_id: RUN_IDS.comparison,
  })
  seedRun(RUN_IDS.tuning, modelById.get(IDS.tuning).config, {
    ...TUNING_REPORT,
    run_id: RUN_IDS.tuning,
  })
  runs.set(RUN_IDS.errorReport, {
    config: modelById.get(IDS.errorReport).config,
    errorStatus: 500,
    errorDetail: MARKERS.errorDetail,
  })
  for (const run of [...CNN_RUNS, ...LORA_RUNS, ...CART_RUNS]) {
    runs.set(run.id, { config: run.config, report: run.result })
  }
  const server = http.createServer(async (req, res) => {
    const u = new URL(req.url || '/', 'http://127.0.0.1')
    const chunks = []
    for await (const chunk of req) chunks.push(chunk)
    const raw = Buffer.concat(chunks).toString('utf8')
    let body = null
    if (raw) {
      try {
        body = JSON.parse(raw)
      } catch {
        body = raw.slice(0, 500)
      }
    }
    const entry = {
      seq: ++seq,
      method: (req.method || 'GET').toUpperCase(),
      path: u.pathname,
      search: u.search,
      body,
      at: Date.now(),
    }
    log.push(entry)
    const sendRaw = (status, contentType, payload) => {
      entry.status = status
      res.writeHead(status, {
        'Content-Type': contentType,
        'Cache-Control': 'no-store',
        'Content-Length': payload.length,
      })
      res.end(payload)
    }
    const send = (status, data) => {
      sendRaw(status, 'application/json; charset=utf-8', Buffer.from(JSON.stringify(data)))
    }
    try {
      const p = u.pathname
      const m = entry.method
      if (m === 'GET' && p === '/api/studio') return send(200, STUDIO)
      if (m === 'GET' && p === '/api/experiments') return send(200, experimentsPayload)
      if (m === 'GET' && p === '/api/tasks') return send(200, [...tasks.values()])
      if (m === 'GET' && p.startsWith('/api/tasks/')) {
        const rawId = p.slice('/api/tasks/'.length)
        let taskId = rawId
        try {
          taskId = decodeURIComponent(rawId)
        } catch {
          /* keep raw */
        }
        const task = tasks.get(taskId)
        if (!task) return send(404, { detail: 'Задача не найдена.' })
        return send(200, task)
      }
      if (m === 'POST' && p === '/api/tasks') {
        if (!body || typeof body !== 'object' || typeof body.name !== 'string' || !body.name.trim())
          return send(422, { detail: 'Введите название задачи.' })
        const id = nextTaskId()
        const now = '2026-03-01T10:00:00.000Z'
        const created = {
          id,
          name: body.name.trim(),
          config: body.config,
          modes: body.modes && typeof body.modes === 'object' ? body.modes : {},
          revision: 1,
          created_at: now,
          updated_at: now,
        }
        tasks.set(id, created)
        return send(200, created)
      }
      if (
        (m === 'PUT' || m === 'DELETE') &&
        p.startsWith('/api/tasks/')
      ) {
        const rawId = p.slice('/api/tasks/'.length)
        let taskId = rawId
        try {
          taskId = decodeURIComponent(rawId)
        } catch {
          /* keep raw */
        }
        const existing = tasks.get(taskId)
        if (!existing) return send(404, { detail: 'Задача не найдена.' })
        if (m === 'DELETE') {
          tasks.delete(taskId)
          return send(204, {})
        }
        const updated = {
          ...existing,
          ...(body && typeof body === 'object' ? body : {}),
          id: existing.id,
          revision: existing.revision + 1,
          updated_at: '2026-03-01T11:00:00.000Z',
        }
        tasks.set(taskId, updated)
        return send(200, updated)
      }
      if (m === 'GET' && p.startsWith('/api/experiments/')) {
        const rest = p.slice('/api/experiments/'.length)
        const slash = rest.indexOf('/')
        const rawSource = slash === -1 ? rest : rest.slice(0, slash)
        const rawId = slash === -1 ? '' : rest.slice(slash + 1)
        let source = rawSource
        let id = rawId
        try {
          source = decodeURIComponent(rawSource)
          id = decodeURIComponent(rawId)
        } catch {
          /* keep raw */
        }
        const item = experimentEntries.get(`${source}/${id}`)
        if (!item) return send(404, { detail: 'Запись не найдена.' })
        const model = modelById.get(item.id)
        const run = [...CNN_RUNS, ...LORA_RUNS, ...CART_RUNS].find((r) => r.id === item.id)
        const config = model?.config ?? run?.config
        return send(200, { item: { ...item, config }, config })
      }
      if (m === 'GET' && p === '/api/neural') return send(200, NEURAL_STATE_FIXTURE)
      if (m === 'GET' && p === '/api/images') return send(200, IMAGES_STATE_FIXTURE)
      if (m === 'GET' && p.startsWith('/api/images/preview/')) {
        return sendRaw(200, 'image/png', TINY_PNG)
      }
      if (m === 'GET' && p === '/api/reinforcement/cartpole')
        return send(200, CARTPOLE_STATE_FIXTURE)
      if (m === 'GET' && p.startsWith('/api/runs/')) {
        const rawId = p.slice('/api/runs/'.length)
        let runId = rawId
        try {
          runId = decodeURIComponent(rawId)
        } catch {
          /* keep raw */
        }
        const snapshot = runs.get(runId)
        if (!snapshot) return send(404, { detail: 'Запуск не найден.' })
        if (snapshot.errorStatus)
          return send(snapshot.errorStatus, { detail: snapshot.errorDetail || 'Ошибка запуска.' })
        return send(200, {
          run_id: runId,
          config: snapshot.config,
          report: snapshot.report,
        })
      }
      if (m === 'GET' && p === '/api/jobs') return send(200, [])
      if (m === 'GET' && p === '/api/course') return send(200, [])
      if (m === 'GET' && p === '/api/course/status')
        return send(200, {
          available: false, expected: 15, candidates: 0, ready: 0,
          missing: Array.from({ length: 15 }, (_, i) => `L${String(i + 1).padStart(2, '0')}_*.ipynb`),
          duplicates: {}, invalid: [], read_errors: [],
          issues: ['Папка ..\\MSU не найдена (ожидается рядом с папкой ML Studio).'],
        })
      if (m === 'GET' && p === '/api/materials') return send(200, [])
      if (m === 'GET' && p === '/api/exercises') return send(200, [])
      if (m === 'GET' && p === '/api/bookmarks') return send(200, [])
      if (m === 'GET' && p === '/api/assistant/settings')
        return send(200, {
          enabled: false,
          active_id: '',
          profiles: [],
          personalization: {
            python_level: 'basic',
            ml_level: 'basic',
            language: 'auto',
            detail: 'medium',
            analogies: 'auto',
            math: 'auto',
            examples: 'auto',
          },
        })
      if (m === 'GET' && p === '/api/assistant/credential')
        return send(200, { configured: false, available: false })
      if (m === 'GET' && p === '/api/assistant/usage')
        return send(200, { cpu: 1, ram: { percent: 10, used: 1e9, total: 8e9 }, gpus: [] })
      if (m === 'GET' && p === '/api/assistant/chat/state')
        return send(200, { messages: [] })
      if (m === 'POST' && p === '/api/profile') {
        if (!DATASETS.some((d) => d.id === body?.dataset))
          return send(404, { detail: `Датасет «${body?.dataset}» не найден.` })
        return send(200, {
          valid: 88,
          duplicates: 0,
          summary: [0, 3.5, 3.2, 1.1, 7],
          correlations: [['petal_len', 0.82]],
          counts: [10, 25, 30, 23],
          edges: [0, 1.75, 3.5, 5.25, 7],
          categories: [['alpha', 30], ['beta', 30]],
        })
      }
      if (m === 'POST' && p === '/api/train') {
        if (trainHold) {
          const hold = trainHold
          trainHold = null
          hold.markStarted()
          await hold.gate
        }
        const cfg = body || {}
        if (cfg.algorithm === 'table') {
          if (cfg.tuning && !cfg.comparison)
            return send(422, { detail: 'Поиск гиперпараметров выполняется через задание.' })
          const runId = nextRunId()
          const report = tableReport(cfg, runId)
          runs.set(runId, { config: cfg, report })
          return send(200, report)
        }
        const runId = nextRunId()
        const result = { ...classicResult(cfg), run_id: runId }
        runs.set(runId, { config: cfg, report: result })
        return send(200, result)
      }
      if (m === 'POST' && p === '/api/jobs') {
        const id = 'jobfixture00000000000000000000001'
        return send(200, {
          id,
          config: body,
          status: 'queued',
          trials: [],
          seconds: 0,
          total: body?.tuning?.trials ?? 1,
          date: '2026-01-12T10:00:00.000Z',
        })
      }
      if (m === 'POST' && p === '/api/save') {
        const cfg = body || {}
        const isTable = cfg.algorithm === 'table'
        const runId = u.searchParams.get('run_id') || undefined
        return send(200, {
          id: '99999999999999999999999999999999',
          date: '2026-01-12T10:00:00.000Z',
          config: isTable && cfg.comparison ? { ...cfg, estimator: 'forest' } : cfg,
          scores: isTable ? tableScores(cfg) : CLASS_SCORES,
          ...(runId ? { run_id: runId } : {}),
        })
      }
      if (m === 'GET' && p.startsWith('/api/report/')) {
        const rawId = p.slice('/api/report/'.length)
        let modelId = rawId
        try {
          modelId = decodeURIComponent(rawId)
        } catch {
          /* keep raw id */
        }
        if (modelId === IDS.comparison) return send(200, COMPARISON_REPORT)
        if (modelId === IDS.tuning) return send(200, TUNING_REPORT)
        if (modelId === IDS.errorReport) return send(500, { detail: MARKERS.errorDetail })
        return send(404, { detail: MARKERS.noReport })
      }
      if (m === 'GET' && p.startsWith('/api/jobs/')) {
        return send(404, { detail: 'Задание не найдено.' })
      }
      if (p.startsWith('/api/')) {
        if (m === 'GET') return send(404, { detail: `Не найдено: ${p}` })
        return send(200, { ok: true })
      }
      return send(404, { detail: 'Not found' })
    } catch (error) {
      return send(500, { detail: `Fixture stub error: ${error.message}` })
    }
  })
  await new Promise((resolve, reject) => {
    server.once('error', reject)
    server.listen(0, '127.0.0.1', resolve)
  })
  return {
    server,
    log,
    port: server.address().port,
    mark: () => log.length,
    since: (mark) => log.slice(mark),
    armTrainHold,
    close: async () => {
      server.closeAllConnections?.()
      await new Promise((resolve) => server.close(resolve))
    },
  }
}

function isForbiddenViewCall(entry) {
  if (!entry.path.startsWith('/api/')) return false
  if (entry.method === 'GET' || entry.method === 'HEAD') return false
  // Profile is a read-only column summary requested by the datasets screen.
  if (entry.method === 'POST' && entry.path === '/api/profile') return false
  return true
}

function describeCalls(calls) {
  const counts = new Map()
  for (const c of calls) {
    const key = `${c.method} ${c.path}`
    counts.set(key, (counts.get(key) || 0) + 1)
  }
  return [...counts.entries()].map(([k, n]) => (n > 1 ? `${k}×${n}` : k)).join(', ')
}

// ---------------------------------------------------------------------------
// Local ports, Vite dev server, Chrome/CDP
// ---------------------------------------------------------------------------

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

async function portIsFree(port) {
  return new Promise((resolve) => {
    const s = net.createServer()
    s.once('error', () => resolve(false))
    s.once('listening', () => s.close(() => resolve(true)))
    s.listen(port, '127.0.0.1')
  })
}

async function findFreePort(start) {
  // Deliberately starts at 18783 and never tries the live 18765 server.
  for (let port = start; port < start + 80; port++) {
    if (port === 18765) continue
    if (await portIsFree(port)) return port
  }
  throw new Error(`No free local port in range ${start}..${start + 79}`)
}

function findChrome(explicit) {
  const candidates = []
  if (explicit) candidates.push(explicit)
  if (process.env.CHROME_PATH) candidates.push(process.env.CHROME_PATH)
  if (process.env.CHROME_BIN) candidates.push(process.env.CHROME_BIN)
  if (process.platform === 'win32') {
    const pf = process.env.ProgramFiles || 'C:\\Program Files'
    const pf86 = process.env['ProgramFiles(x86)'] || 'C:\\Program Files (x86)'
    const local = process.env.LOCALAPPDATA || ''
    candidates.push(
      path.join(pf, 'Google', 'Chrome', 'Application', 'chrome.exe'),
      path.join(pf86, 'Google', 'Chrome', 'Application', 'chrome.exe'),
      local && path.join(local, 'Google', 'Chrome', 'Application', 'chrome.exe'),
      path.join(pf86, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
      path.join(pf, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
      'C:\\Program Files\\Chromium\\Application\\chrome.exe',
    )
  } else if (process.platform === 'darwin') {
    candidates.push(
      '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
      '/Applications/Chromium.app/Contents/MacOS/Chromium',
      '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
    )
  } else {
    candidates.push(
      '/usr/bin/google-chrome',
      '/usr/bin/google-chrome-stable',
      '/usr/bin/chromium',
      '/usr/bin/chromium-browser',
      '/snap/bin/chromium',
    )
  }
  return candidates.find((p) => p && fs.existsSync(p)) || null
}

async function startVite(port, apiPort) {
  const cacheDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlstudio-nav-vite-'))
  const vite = await createViteServer({
    root: FRONTEND,
    configFile: false,
    cacheDir,
    logLevel: opts.verbose ? 'info' : 'error',
    server: {
      host: '127.0.0.1',
      port,
      strictPort: true,
      proxy: {
        '/api': { target: `http://127.0.0.1:${apiPort}`, changeOrigin: true },
      },
    },
  })
  await vite.listen()
  return {
    vite,
    port,
    cacheDir,
    close: async () => {
      try {
        await vite.close()
      } catch {
        /* ignore */
      }
      try {
        fs.rmSync(cacheDir, { recursive: true, force: true, maxRetries: 3, retryDelay: 100 })
      } catch {
        /* ignore */
      }
    },
  }
}

class CDP {
  constructor(url) {
    this.url = url
    this.nextId = 0
    this.pending = new Map()
    this.listeners = new Map()
    this.closed = false
    this.ws = new WebSocket(url)
  }

  async open() {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('CDP WebSocket open timeout')), 15000)
      this.ws.addEventListener(
        'open',
        () => {
          clearTimeout(timer)
          resolve()
        },
        { once: true },
      )
      this.ws.addEventListener(
        'error',
        () => {
          clearTimeout(timer)
          reject(new Error('CDP WebSocket connection failed'))
        },
        { once: true },
      )
    })
    this.ws.addEventListener('message', (event) => {
      let msg
      try {
        const data = typeof event.data === 'string' ? event.data : Buffer.from(event.data).toString('utf8')
        msg = JSON.parse(data)
      } catch {
        return
      }
      if (msg.id) {
        const pending = this.pending.get(msg.id)
        if (!pending) return
        this.pending.delete(msg.id)
        if (msg.error) pending.reject(new Error(`${pending.method}: ${msg.error.message || JSON.stringify(msg.error)}`))
        else pending.resolve(msg.result || {})
        return
      }
      if (msg.method) {
        for (const fn of this.listeners.get(msg.method) || []) {
          try {
            fn(msg.params || {}, msg.sessionId)
          } catch {
            /* listener errors must not break CDP */
          }
        }
      }
    })
    this.ws.addEventListener('close', () => {
      this.closed = true
      for (const pending of this.pending.values())
        pending.reject(new Error(`CDP closed while waiting for ${pending.method}`))
      this.pending.clear()
    })
    return this
  }

  send(method, params = {}, sessionId) {
    if (this.closed) return Promise.reject(new Error(`CDP closed before ${method}`))
    const id = ++this.nextId
    const payload = { id, method, params }
    if (sessionId) payload.sessionId = sessionId
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, method })
      try {
        this.ws.send(JSON.stringify(payload))
      } catch (error) {
        this.pending.delete(id)
        reject(error)
      }
    })
  }

  on(method, fn) {
    if (!this.listeners.has(method)) this.listeners.set(method, new Set())
    this.listeners.get(method).add(fn)
    return () => this.listeners.get(method)?.delete(fn)
  }
}

class PageSession {
  constructor(cdp, sessionId, targetId, baseUrl) {
    this.cdp = cdp
    this.sessionId = sessionId
    this.targetId = targetId
    this.baseUrl = baseUrl
    this.inflight = new Set()
    this.lastNetwork = Date.now()
    this.loadWaiters = []
    this.requests = []
    this.exceptions = []
    this.offs = []
  }

  async init(viewport = { width: 1366, height: 900, mobile: false, deviceScaleFactor: 1 }) {
    const send = (method, params) => this.cdp.send(method, params, this.sessionId)
    await send('Page.enable')
    await send('Runtime.enable')
    await send('Network.enable')
    try {
      await send('Log.enable')
    } catch {
      /* optional */
    }
    await send('Emulation.setDeviceMetricsOverride', {
      width: viewport.width,
      height: viewport.height,
      deviceScaleFactor: viewport.deviceScaleFactor ?? 1,
      mobile: Boolean(viewport.mobile),
    })
    this.offs.push(
      this.cdp.on('Page.loadEventFired', (params, sessionId) => {
        if (sessionId !== this.sessionId) return
        const waiters = this.loadWaiters
        this.loadWaiters = []
        for (const resolve of waiters) resolve(true)
      }),
    )
    this.offs.push(
      this.cdp.on('Network.requestWillBeSent', (params, sessionId) => {
        if (sessionId !== this.sessionId) return
        this.inflight.add(params.requestId)
        this.lastNetwork = Date.now()
        this.requests.push({
          url: params.request?.url || '',
          method: params.request?.method || 'GET',
          at: Date.now(),
        })
      }),
    )
    const done = (params, sessionId) => {
      if (sessionId !== this.sessionId) return
      this.inflight.delete(params.requestId)
      this.lastNetwork = Date.now()
    }
    this.offs.push(this.cdp.on('Network.loadingFinished', done))
    this.offs.push(this.cdp.on('Network.loadingFailed', done))
    this.offs.push(
      this.cdp.on('Runtime.exceptionThrown', (params, sessionId) => {
        if (sessionId !== this.sessionId) return
        const d = params.exceptionDetails
        this.exceptions.push(d?.exception?.description || d?.text || 'runtime exception')
      }),
    )
  }

  async evaluate(fn, ...args) {
    const expression = `(${fn.toString()})(${args.map((arg) => JSON.stringify(arg)).join(',')})`
    const result = await this.cdp.send(
      'Runtime.evaluate',
      { expression, returnByValue: true, awaitPromise: true, userGesture: true },
      this.sessionId,
    )
    if (result.exceptionDetails) {
      const d = result.exceptionDetails
      throw new Error(`Browser evaluate failed: ${d.exception?.description || d.text || 'unknown error'}`)
    }
    return result.result?.value
  }

  nextLoad(timeout = 15000) {
    return new Promise((resolve) => {
      let settled = false
      const timer = setTimeout(() => {
        if (settled) return
        settled = true
        resolve(false)
      }, timeout)
      this.loadWaiters.push((value) => {
        if (settled) return
        settled = true
        clearTimeout(timer)
        resolve(value)
      })
    })
  }

  async waitForAppReady(timeout = 15000) {
    const deadline = Date.now() + timeout
    while (Date.now() < deadline) {
      try {
        const info = await this.evaluate(() => ({
          href: location.href,
          ready: document.readyState,
          rootChildren: document.querySelector('#root')?.children.length ?? 0,
          textLength: (document.body?.innerText || '').length,
        }))
        if (
          info.href.startsWith(this.baseUrl) &&
          info.ready === 'complete' &&
          info.rootChildren > 0 &&
          info.textLength > 0
        )
          return true
      } catch {
        /* document may be in navigation */
      }
      await sleep(70)
    }
    return false
  }

  async waitForQuiet(quiet = 320, timeout = 15000) {
    const deadline = Date.now() + timeout
    let stableSince = 0
    let lastReadyCheck = 0
    let ready = false
    while (Date.now() < deadline) {
      const idle = this.inflight.size === 0 && Date.now() - this.lastNetwork >= quiet
      if (idle) {
        if (Date.now() - lastReadyCheck > 200) {
          lastReadyCheck = Date.now()
          try {
            ready = await this.evaluate(
              () =>
                document.readyState === 'complete' &&
                Boolean(document.body) &&
                (document.body.innerText || '').length > 0,
            )
          } catch {
            ready = false
          }
        }
        if (ready) {
          if (!stableSince) stableSince = Date.now()
          if (Date.now() - stableSince >= quiet) return true
        } else {
          stableSince = 0
        }
      } else {
        stableSince = 0
      }
      await sleep(60)
    }
    return false
  }

  async goto(route) {
    const url = this.baseUrl + '/' + route
    let sameDocument = false
    try {
      const current = await this.evaluate(() => location.href)
      sameDocument =
        current.startsWith(this.baseUrl) &&
        current.split('#')[0] === url.split('#')[0] &&
        current !== 'about:blank'
    } catch {
      sameDocument = false
    }
    this.inflight.clear()
    this.lastNetwork = Date.now()
    if (sameDocument) {
      await this.evaluate((next) => {
        window.location.href = next
      }, url)
      await sleep(80)
      await this.waitForAppReady()
      await this.waitForQuiet()
      return
    }
    const loaded = this.nextLoad(15000)
    await this.cdp.send('Page.navigate', { url }, this.sessionId)
    await loaded
    await this.waitForAppReady()
    await this.waitForQuiet()
  }

  async reload() {
    this.inflight.clear()
    this.lastNetwork = Date.now()
    const loaded = this.nextLoad(15000)
    await this.cdp.send('Page.reload', { ignoreCache: true }, this.sessionId)
    await loaded
    await this.waitForAppReady()
    await this.waitForQuiet()
  }

  async setHash(hash, { quiet = 320 } = {}) {
    await this.evaluate((value) => {
      location.hash = value
    }, hash)
    await this.waitForQuiet(quiet)
  }

  async snapshot() {
    return this.evaluate(() => {
      const norm = (s) => (s || '').replace(/\s+/g, ' ').trim()
      const main = document.querySelector('main') || document.body
      const selects = [...document.querySelectorAll('main select')].map((select) => ({
        value: select.value,
        label: select.getAttribute('aria-label') || select.name || '',
        text: norm(select.selectedOptions?.[0]?.textContent || ''),
      }))
      const inputValues = [...document.querySelectorAll('main input')]
        .filter((input) => !['checkbox', 'radio', 'range', 'file', 'hidden', 'button', 'submit'].includes(input.type))
        .map((input) => input.value)
        .filter(Boolean)
      const links = [...document.querySelectorAll('a[href]')]
        .map((a) => ({
          href: a.getAttribute('href') || '',
          text: norm(a.innerText || a.getAttribute('aria-label') || '').slice(0, 120),
        }))
        .slice(0, 250)
      const clickables = [...document.querySelectorAll('button, a, [role="button"]')]
        .filter((el) => {
          const r = el.getBoundingClientRect()
          const style = window.getComputedStyle(el)
          return r.width > 0 && r.height > 0 && style.visibility !== 'hidden' && style.display !== 'none'
        })
        .map((el) => norm(el.innerText || el.getAttribute('aria-label') || el.getAttribute('title') || '').slice(0, 80))
        .filter(Boolean)
        .slice(0, 150)
      const active = document.activeElement
      const pressedTexts = [
        ...document.querySelectorAll(
          '[aria-pressed="true"], [aria-selected="true"], [aria-current="page"], [aria-current="true"], .selected, .is-selected, [data-state="selected"]',
        ),
      ]
        .filter((el) => {
          const r = el.getBoundingClientRect()
          const style = window.getComputedStyle(el)
          return r.width > 0 && r.height > 0 && style.visibility !== 'hidden' && style.display !== 'none'
        })
        .map((el) => norm(el.innerText || el.textContent || ''))
        .filter(Boolean)
        .slice(0, 80)
      const checkboxes = [...document.querySelectorAll('main input[type="checkbox"]')].map((box) => ({
        checked: box.checked,
        text: norm(box.closest('label')?.innerText || box.closest('tr')?.innerText || ''),
      }))
      const visibleDialog = [
        ...document.querySelectorAll('[role="dialog"], dialog[open]'),
      ].filter((el) => {
        const r = el.getBoundingClientRect()
        const style = window.getComputedStyle(el)
        return r.width > 0 && r.height > 0 && style.visibility !== 'hidden' && style.display !== 'none'
      })
      const clipped = [...document.querySelectorAll('main button, main a[href], header button, header a[href]')]
        .filter((el) => {
          const r = el.getBoundingClientRect()
          const style = window.getComputedStyle(el)
          return r.width > 0 && r.height > 0 && style.visibility !== 'hidden' && style.display !== 'none'
        })
        .filter((el) => {
          let parent = el.parentElement
          while (parent && parent !== document.body) {
            const style = window.getComputedStyle(parent)
            if (
              /(auto|scroll)/.test(style.overflowX) &&
              parent.scrollWidth > parent.clientWidth + 1
            )
              return false
            parent = parent.parentElement
          }
          const r = el.getBoundingClientRect()
          return r.left < -1 || r.right > window.innerWidth + 1
        })
        .map((el) => norm(el.innerText || el.getAttribute('aria-label') || '').slice(0, 60))
        .filter(Boolean)
        .slice(0, 20)
      return {
        href: location.href,
        hash: location.hash,
        title: document.title,
        mainText: (main.innerText || '').slice(0, 40000),
        mainContent: (main.textContent || '').slice(0, 120000),
        selects,
        inputValues,
        links,
        clickables,
        alerts: [...document.querySelectorAll('[role="alert"]')].map((el) => norm(el.innerText)).filter(Boolean),
        dialogsOpen: document.querySelectorAll('dialog[open]').length,
        visibleDialogs: visibleDialog.map((el) => norm(el.innerText || '').slice(0, 20000)),
        activeElement: active
          ? {
              tag: active.tagName,
              type: active.type || '',
              value: typeof active.value === 'string' ? active.value : '',
              placeholder: active.getAttribute?.('placeholder') || '',
              ariaLabel: active.getAttribute?.('aria-label') || '',
              text: norm(active.innerText || '').slice(0, 100),
            }
          : null,
        pressedTexts,
        checkboxes,
        clipped,
        overflow: Math.max(
          document.documentElement.scrollWidth - window.innerWidth,
          document.body ? document.body.scrollWidth - window.innerWidth : 0,
        ),
        innerWidth: window.innerWidth,
      }
    })
  }

  async pressKey(key, code = key, windowsVirtualKeyCode = 0) {
    await this.cdp.send(
      'Input.dispatchKeyEvent',
      {
        type: 'keyDown',
        key,
        code,
        windowsVirtualKeyCode,
        nativeVirtualKeyCode: windowsVirtualKeyCode,
      },
      this.sessionId,
    )
    await this.cdp.send(
      'Input.dispatchKeyEvent',
      {
        type: 'keyUp',
        key,
        code,
        windowsVirtualKeyCode,
        nativeVirtualKeyCode: windowsVirtualKeyCode,
      },
      this.sessionId,
    )
  }

  async setSearchValue(value, scope = 'auto') {
    return this.evaluate(
      (val, scopeMode) => {
        const visible = (el) => {
          const r = el.getBoundingClientRect()
          const style = window.getComputedStyle(el)
          return r.width > 0 && r.height > 0 && style.visibility !== 'hidden' && style.display !== 'none'
        }
        const all = [...document.querySelectorAll('input')].filter((input) => {
          if (!visible(input)) return false
          const label = `${input.getAttribute('aria-label') || ''} ${input.placeholder || ''} ${input.type}`
          if (!(input.type === 'search' || input.getAttribute('role') === 'searchbox' || /поиск|search|метод, тема/i.test(label)))
            return false
          if (scopeMode === 'dialog') return Boolean(input.closest('[role="dialog"], dialog[open]'))
          if (scopeMode === 'main') return Boolean(input.closest('main'))
          if (scopeMode === 'journal') return Boolean(input.closest('.saved-models'))
          return true
        })
        const input = all[0]
        if (!input) return { ok: false, count: 0 }
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set
        setter?.call(input, val)
        input.dispatchEvent(new Event('input', { bubbles: true }))
        input.dispatchEvent(new Event('change', { bubbles: true }))
        input.focus()
        return {
          ok: true,
          aria: input.getAttribute('aria-label') || '',
          placeholder: input.placeholder || '',
          value: input.value,
        }
      },
      value,
      scope,
    )
  }

  async setSelectByLabel(patternSource, value) {
    return this.evaluate(
      (source, nextValue) => {
        const re = new RegExp(source, 'i')
        const norm = (s) => (s || '').replace(/\s+/g, ' ').trim()
        const selects = [...document.querySelectorAll('main select')].filter((select) => {
          const r = select.getBoundingClientRect()
          const style = window.getComputedStyle(select)
          return r.width > 0 && r.height > 0 && style.visibility !== 'hidden' && style.display !== 'none'
        })
        const select = selects.find((item) => {
          const forLabel =
            item.id &&
            [...document.querySelectorAll('label')].find((label) => label.htmlFor === item.id)
          const label = norm(
            `${item.getAttribute('aria-label') || ''} ${item.closest('label')?.innerText || ''} ${forLabel?.innerText || ''}`,
          )
          return re.test(label)
        })
        if (!select) {
          return {
            ok: false,
            selects: selects.map((s) => ({
              label: s.getAttribute('aria-label') || '',
              parent: norm(s.closest('label')?.innerText || '').slice(0, 80),
              value: s.value,
            })),
          }
        }
        const options = [...select.options].map((o) => o.value)
        if (!options.includes(nextValue)) {
          return { ok: false, missingOption: true, options, value: select.value }
        }
        const previous = select.value
        const setter = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')?.set
        setter?.call(select, nextValue)
        select.dispatchEvent(new Event('change', { bubbles: true }))
        return { ok: true, previous, value: select.value }
      },
      patternSource,
      value,
    )
  }

  async waitFor(fn, ...args) {
    const deadline = Date.now() + 10000
    while (Date.now() < deadline) {
      try {
        const value = await this.evaluate(fn, ...args)
        if (value) return value
      } catch {
        /* page may still be committing a route */
      }
      await sleep(70)
    }
    return null
  }

  async readFormState() {
    return this.evaluate(() => {
      const norm = (s) => (s || '').replace(/\s+/g, ' ').trim()
      const selects = [...document.querySelectorAll('main select')].map((select) => ({
        value: select.value,
        label: select.getAttribute('aria-label') || '',
        parent: norm(select.closest('label')?.innerText || '').slice(0, 160),
        text: norm(select.selectedOptions?.[0]?.textContent || ''),
      }))
      const checkedFeatures = [...document.querySelectorAll('main input[type="checkbox"]:checked')]
        .map((box) => norm(box.closest('label')?.innerText || box.closest('tr')?.innerText || ''))
      const pressedButtons = [...document.querySelectorAll('main [aria-pressed="true"]')].map((el) =>
        norm(el.innerText || ''),
      )
      return {
        selects,
        checkedFeatures,
        pressedButtons,
        hash: location.hash,
        mainText: norm(document.querySelector('main')?.innerText || ''),
      }
    })
  }

  async clickTrainButton() {
    return this.evaluate(() => {
      const norm = (s) => (s || '').replace(/\s+/g, ' ').trim()
      const buttons = [...document.querySelectorAll('button')].filter((b) => {
        const r = b.getBoundingClientRect()
        const style = window.getComputedStyle(b)
        return (
          !b.disabled &&
          r.width > 0 &&
          r.height > 0 &&
          style.visibility !== 'hidden' &&
          style.display !== 'none'
        )
      })
      const candidates = buttons.filter((b) => /обуч|пересчит|запуст|тренир|^train\b/i.test(norm(b.innerText)))
      if (!candidates.length) {
        return { ok: false, buttons: buttons.map((b) => norm(b.innerText)).filter(Boolean).slice(0, 40) }
      }
      const chosen = candidates[0]
      const text = norm(chosen.innerText)
      chosen.click()
      return { ok: true, text }
    })
  }

  async clickOpenForMarker(marker, otherMarkers = []) {
    return this.evaluate((markerText, others) => {
      const norm = (s) => (s || '').replace(/\s+/g, ' ').trim()
      const visible = (el) => {
        const r = el.getBoundingClientRect()
        const style = window.getComputedStyle(el)
        return (
          r.width > 0 &&
          r.height > 0 &&
          style.visibility !== 'hidden' &&
          style.display !== 'none' &&
          !el.disabled
        )
      }
      const all = [...document.querySelectorAll('a, button, [role="button"]')].filter(visible)
      const actionLike = all.filter((el) => {
        const text = norm(`${el.innerText || ''} ${el.getAttribute('aria-label') || ''} ${el.getAttribute('title') || ''}`)
        return (
          /открыть|просмотр|подробнее|open|view/i.test(text) &&
          !/прогноз|predict|удал|delete|скача|download/i.test(text)
        )
      })
      for (const el of actionLike) {
        let node = el
        let row = null
        for (let depth = 0; node && depth < 10; depth++, node = node.parentElement) {
          const rowText = norm(node.innerText || node.textContent || '')
          const hasMarker = rowText.includes(markerText)
          const hasOther = others.some((other) => rowText.includes(other))
          if (hasMarker && !hasOther) {
            row = node
            break
          }
          // Climbed from this action into a shared list/main container.
          if (hasMarker && hasOther) break
        }
        if (row) {
          const info = {
            ok: true,
            tag: el.tagName,
            href: el.getAttribute('href'),
            text: norm(el.innerText || el.getAttribute('aria-label') || ''),
          }
          el.click()
          return info
        }
      }
      const markerVisible = (document.querySelector('main')?.innerText || '').includes(markerText)
      return {
        ok: false,
        markerVisible,
        actions: actionLike.map((el) => norm(el.innerText || el.getAttribute('aria-label') || '')).slice(0, 40),
        rowHints: [...document.querySelectorAll('a[href]')]
          .map((a) => a.getAttribute('href') || '')
          .filter((href) => /practice\/saved|models/.test(href))
          .slice(0, 30),
      }
    }, marker, otherMarkers)
  }

  async clickByText(patternSource, flags = 'i') {
    return this.evaluate(
      (source, flagsText) => {
        const re = new RegExp(source, flagsText)
        const norm = (s) => (s || '').replace(/\s+/g, ' ').trim()
        const candidates = [...document.querySelectorAll('a, button, [role="button"]')].filter((el) => {
          const r = el.getBoundingClientRect()
          const style = window.getComputedStyle(el)
          return (
            r.width > 0 &&
            r.height > 0 &&
            style.visibility !== 'hidden' &&
            style.display !== 'none' &&
            !el.disabled
          )
        })
        const found = candidates.find((el) =>
          re.test(norm(`${el.innerText || ''} ${el.getAttribute('aria-label') || ''}`)),
        )
        if (!found) return { ok: false, sample: candidates.map((el) => norm(el.innerText)).slice(0, 30) }
        const info = { ok: true, tag: found.tagName, href: found.getAttribute('href'), text: norm(found.innerText) }
        found.click()
        return info
      },
      patternSource,
      flags,
    )
  }

  async clickSelector(selector) {
    return this.evaluate((sel) => {
      const el = [...document.querySelectorAll(sel)].find((node) => {
        const r = node.getBoundingClientRect()
        const style = window.getComputedStyle(node)
        return r.width > 0 && r.height > 0 && style.visibility !== 'hidden' && style.display !== 'none'
      })
      if (!el) return { ok: false, selector: sel }
      const info = {
        ok: true,
        tag: el.tagName,
        text: (el.innerText || el.getAttribute('aria-label') || '').replace(/\s+/g, ' ').trim().slice(0, 80),
        href: el.getAttribute('href'),
      }
      el.click()
      return info
    }, selector)
  }

  async clickGroupButton(groupLabel, textSource) {
    return this.evaluate(
      (labelText, source) => {
        const re = new RegExp(source, 'i')
        const norm = (s) => (s || '').replace(/\s+/g, ' ').trim()
        const group = [...document.querySelectorAll('[role="group"], [role="radiogroup"]')].find(
          (el) => (el.getAttribute('aria-label') || '') === labelText,
        )
        if (!group) return { ok: false, reason: 'group not found', label: labelText }
        const button = [...group.querySelectorAll('button, [role="button"], [role="radio"]')].find((el) => {
          const r = el.getBoundingClientRect()
          const style = window.getComputedStyle(el)
          return (
            r.width > 0 &&
            r.height > 0 &&
            style.visibility !== 'hidden' &&
            style.display !== 'none' &&
            re.test(norm(el.innerText || el.getAttribute('aria-label') || ''))
          )
        })
        if (!button) {
          return {
            ok: false,
            reason: 'button not found',
            buttons: [...group.querySelectorAll('button')].map((el) => norm(el.innerText)),
          }
        }
        const info = { ok: true, text: norm(button.innerText || ''), pressed: button.getAttribute('aria-pressed') }
        button.click()
        return info
      },
      groupLabel,
      textSource,
    )
  }

  async clickDialogLink(hrefPart) {
    return this.evaluate((part) => {
      const norm = (s) => (s || '').replace(/\s+/g, ' ').trim()
      const dialog = [...document.querySelectorAll('[role="dialog"], dialog[open]')].find((el) => {
        const r = el.getBoundingClientRect()
        const style = window.getComputedStyle(el)
        return r.width > 0 && r.height > 0 && style.visibility !== 'hidden' && style.display !== 'none'
      })
      if (!dialog) return { ok: false, reason: 'dialog not found' }
      const link = [...dialog.querySelectorAll('a[href]')].find((a) =>
        (a.getAttribute('href') || '').includes(part),
      )
      if (!link) {
        return {
          ok: false,
          reason: 'link not found',
          links: [...dialog.querySelectorAll('a[href]')].map((a) => a.getAttribute('href')),
        }
      }
      const info = {
        ok: true,
        href: link.getAttribute('href'),
        text: norm(link.innerText || '').slice(0, 80),
      }
      link.click()
      return info
    }, hrefPart)
  }

  async clickTab(textSource) {
    return this.evaluate((source) => {
      const re = new RegExp(source, 'i')
      const norm = (s) => (s || '').replace(/\s+/g, ' ').trim()
      const tabs = [...document.querySelectorAll('[role="tab"]')].filter((el) => {
        const r = el.getBoundingClientRect()
        const style = window.getComputedStyle(el)
        return r.width > 0 && r.height > 0 && style.visibility !== 'hidden' && style.display !== 'none'
      })
      const tab = tabs.find((el) => re.test(norm(el.innerText || el.getAttribute('aria-label') || '')))
      if (!tab)
        return { ok: false, tabs: tabs.map((el) => norm(el.innerText || el.getAttribute('aria-label') || '')) }
      const info = { ok: true, text: norm(tab.innerText || ''), selected: tab.getAttribute('aria-selected') }
      tab.click()
      return info
    }, textSource)
  }

  async close() {
    for (const off of this.offs) {
      try {
        off()
      } catch {
        /* ignore */
      }
    }
  }
}

async function launchChrome(chromePath) {
  const profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlstudio-nav-chrome-'))
  const debugPort = await findFreePort(19000)
  const args = [
    '--headless=new',
    `--remote-debugging-port=${debugPort}`,
    `--user-data-dir=${profileDir}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-background-networking',
    '--disable-component-update',
    '--disable-sync',
    '--disable-default-apps',
    '--disable-extensions',
    '--disable-popup-blocking',
    '--metrics-recording-only',
    '--mute-audio',
    '--hide-scrollbars',
    '--disable-gpu',
    '--window-size=1366,900',
    '--lang=ru-RU',
    'about:blank',
  ]
  const child = spawn(chromePath, args, { stdio: ['ignore', 'ignore', 'pipe'], windowsHide: true })
  let stderr = ''
  child.stderr?.on('data', (chunk) => {
    if (stderr.length < 6000) stderr += chunk.toString('utf8')
  })
  let exited = null
  child.once('exit', (code, signal) => {
    exited = { code, signal }
  })
  const deadline = Date.now() + 20000
  let version = null
  while (Date.now() < deadline) {
    if (exited) break
    try {
      const res = await fetch(`http://127.0.0.1:${debugPort}/json/version`)
      if (res.ok) {
        version = await res.json()
        break
      }
    } catch {
      /* not ready yet */
    }
    await sleep(150)
  }
  if (!version) {
    try {
      child.kill()
    } catch {
      /* ignore */
    }
    throw new Error(
      `Chrome/Chromium did not expose CDP on port ${debugPort}` +
        (exited ? ` (exited: ${JSON.stringify(exited)})` : '') +
        (stderr ? `: ${stderr.trim().slice(0, 1000)}` : ''),
    )
  }
  return {
    child,
    profileDir,
    debugPort,
    wsUrl: version.webSocketDebuggerUrl,
    browser: version.Browser,
    stderr: () => stderr,
    close: async () => {
      try {
        child.kill()
      } catch {
        /* ignore */
      }
      if (process.platform === 'win32' && child.pid) {
        spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { stdio: 'ignore' })
      } else {
        try {
          process.kill(child.pid, 'SIGKILL')
        } catch {
          /* already gone */
        }
      }
      await sleep(150)
      try {
        fs.rmSync(profileDir, { recursive: true, force: true, maxRetries: 8, retryDelay: 150 })
      } catch {
        /* temp profile may stay briefly locked on Windows */
      }
    },
  }
}

async function createScenario(cdp, baseUrl, viewport, fn) {
  const context = await cdp.send('Target.createBrowserContext', { disposeOnDetach: true })
  let targetId = null
  let page = null
  try {
    const target = await cdp.send('Target.createTarget', {
      url: 'about:blank',
      browserContextId: context.browserContextId,
    })
    targetId = target.targetId
    const attached = await cdp.send('Target.attachToTarget', { targetId, flatten: true })
    page = new PageSession(cdp, attached.sessionId, targetId, baseUrl)
    await page.init(viewport || undefined)
    return await fn(page)
  } finally {
    if (page) await page.close()
    if (targetId) {
      try {
        await cdp.send('Target.closeTarget', { targetId })
      } catch {
        /* ignore */
      }
    }
    try {
      await cdp.send('Target.disposeBrowserContext', { browserContextId: context.browserContextId })
    } catch {
      /* ignore */
    }
  }
}

// ---------------------------------------------------------------------------
// Semantic assertions shared by scenarios
// ---------------------------------------------------------------------------

const MISSING_WORDS =
  /(не\s+найд|не\s+удал|отсутств|недоступ|нет\s+данн|нет\s+такого|не\s+хватает|нужн|удал[её]н|поврежд|ошибк|not\s+found|missing|unavailable|failed|error|выбер|укажите)/i

const DATA_SUBJECT = /(набор|датасет|таблиц|файл|dataset|table|data)/i
const MODEL_SUBJECT = /(модел|запис|отч[её]т|документ|model|record|report)/i

function expect(condition, message) {
  if (!condition) throw new Error(message)
}

function expectAll(checks, header = '') {
  const failed = checks.filter((c) => !c.ok).map((c) => c.message)
  if (failed.length) throw new Error((header ? header + ': ' : '') + failed.join('; '))
}

function forbiddenMessage(calls, context) {
  const bad = calls.filter(isForbiddenViewCall)
  if (!bad.length) return null
  return `${context}: unexpected background work — ${describeCalls(bad)} (all: ${describeCalls(calls) || 'none'})`
}

function selectedDatasetIds(state) {
  return state.selects
    .map((s) => s.value)
    .filter((v) => AVAILABLE_DATASET_IDS.has(v) || v === MISSING_DATASET_ID || v === UNKNOWN_DATASET_ID)
}

function stateHas(state, needle) {
  return Boolean(needle) && (state.mainContent.includes(needle) || state.mainText.includes(needle))
}

function hasReturnLink(state) {
  return (
    state.links.some((l) => l.href === '#models' || l.href.startsWith('#models?') || l.href === '#datasets' || l.href === '#datasets?' || l.href === '#lab') ||
    state.clickables.some((t) => /к экспериментам|к моделям|к датасетам|назад|к каталогу|к практике|на главную/i.test(t))
  )
}

function explainMissing(state, subjectRegex, what) {
  const text = `${state.mainText} ${state.alerts.join(' ')}`
  const hasMissing = MISSING_WORDS.test(text)
  const hasSubject = subjectRegex.test(text)
  const ok = hasMissing && hasSubject && !/titanic|титаник/i.test(text)
  return {
    ok,
    message: ok
      ? ''
      : `${what}: expected an understandable message (missing/unavailable + subject), got text="${text.slice(0, 420).replace(/\s+/g, ' ')}"`,
  }
}

function checkSavedIdentity(spec, state) {
  const bad = []
  if (spec.key === 'classic') {
    if (!stateHas(state, 'Wine demo')) bad.push('classic record does not name dataset "Wine demo"')
    if (!stateHas(state, 'label_wine')) bad.push('classic record does not show target "label_wine"')
    if (!stateHas(state, 'k') || !stateHas(state, '7'))
      bad.push('classic record does not show saved k=7 parameter')
  } else if (spec.key === 'singleIris') {
    if (!stateHas(state, 'Iris demo')) bad.push('single table record does not name dataset "Iris demo"')
    if (!stateHas(state, 'species_iris')) bad.push('single table record does not show target "species_iris"')
    if (/titanic|титаник/i.test(state.mainText)) bad.push('single table record substituted Titanic')
  } else if (spec.key === 'singleOrders') {
    if (!stateHas(state, 'orders_demo.csv')) bad.push('second table record does not name dataset "orders_demo.csv"')
    if (!stateHas(state, 'repeat_orders')) bad.push('second table record does not show target "repeat_orders"')
    if (state.mainText.includes('species_iris')) bad.push('second table record leaked iris settings')
  } else if (spec.key === 'comparison') {
    if (!stateHas(state, MARKERS.comparisonImportance))
      bad.push(`comparison report marker "${MARKERS.comparisonImportance}" not rendered`)
  } else if (spec.key === 'tuning') {
    if (!stateHas(state, MARKERS.tuningPreview))
      bad.push(`tuning report marker "${MARKERS.tuningPreview}" not rendered`)
  } else if (spec.key === 'missingDataset') {
    const missing = explainMissing(state, DATA_SUBJECT, 'missing dataset record')
    if (!missing.ok) bad.push(missing.message)
    const fallback = selectedDatasetIds(state).filter((id) => AVAILABLE_DATASET_IDS.has(id))
    if (fallback.length) bad.push(`missing dataset fell back to existing dataset(s): ${fallback.join(', ')}`)
  } else if (spec.key === 'errorReport') {
    const text = `${state.mainText} ${state.alerts.join(' ')}`
    if (!/(отч[её]т|report)/i.test(text) || !/(ошибк|не удалось|поврежд|недоступ|error)/i.test(text))
      bad.push(`error report state is not explained: "${text.slice(0, 300).replace(/\s+/g, ' ')}"`)
    if (/titanic|титаник/i.test(text)) bad.push('error report fell back to Titanic')
  }
  return bad
}

function checkSavedCalls(spec, calls, mark) {
  const bad = []
  const forbidden = forbiddenMessage(calls, `saved/${spec.key}`)
  if (forbidden) bad.push(forbidden)
  const modelSpec = SAVED.find((model) => model.id === spec.id)
  const acceptedReportPaths = new Set([
    `/api/report/${spec.id}`,
    `/api/runs/${spec.id}`,
    ...(modelSpec?.run_id ? [`/api/runs/${modelSpec.run_id}`] : []),
  ])
  const reports = calls.filter(
    (c) => c.method === 'GET' && acceptedReportPaths.has(c.path),
  )
  if (spec.expectReport && !reports.length)
    bad.push(
      `saved/${spec.key}: expected read of GET /api/report/${spec.id} or GET /api/runs/<run_id>`,
    )
  if (spec.expectReport && reports.some((r) => r.status !== 200 && spec.key !== 'errorReport'))
    bad.push(`saved/${spec.key}: report read returned ${reports.map((r) => r.status).join(',')}`)
  if (spec.key === 'errorReport' && !reports.length)
    bad.push(`saved/${spec.key}: expected failed report/run read`)
  const trains = calls.filter((c) => c.method === 'POST' && c.path === '/api/train')
  if (trains.length) bad.push(`saved/${spec.key}: POST /api/train called ${trains.length} time(s)`)
  const jobs = calls.filter(
    (c) => c.method === 'POST' && (c.path === '/api/jobs' || c.path.startsWith('/api/jobs/')),
  )
  if (jobs.length) bad.push(`saved/${spec.key}: jobs endpoint called ${jobs.length} time(s)`)
  void mark
  return bad
}

async function ensureSavedList(page) {
  let state = await page.snapshot()
  const allVisible = () => SAVED.every((m) => stateHas(state, m.config.target))
  if (allVisible()) return { state, via: 'direct' }
  const link = state.links.find((l) => /models\?.*view=saved|models\?view=saved/.test(l.href))
  if (link) {
    await page.setHash('#' + link.href.replace(/^#/, ''))
    state = await page.snapshot()
    if (allVisible()) return { state, via: 'view=saved link' }
  }
  const click = await page.clickByText('мои модели|сохран[её]нные модели|saved', 'i')
  if (click.ok) {
    await page.waitForQuiet()
    state = await page.snapshot()
    if (allVisible()) return { state, via: 'tab click' }
  }
  return { state, via: 'not found' }
}

function missingTargets(state) {
  return SAVED.map((m) => m.config.target).filter((target) => !stateHas(state, target))
}

async function checkF5(page, markBefore, context) {
  const mark = markBefore
  await page.reload()
  const calls = api.since(mark)
  return { state: await page.snapshot(), calls, forbidden: forbiddenMessage(calls, `F5 ${context}`) }
}

function shortRunId(id) {
  return id.length > 10 ? id.slice(0, 8) : id
}

function runEvidence(state, id) {
  const short = shortRunId(id)
  const selectMatch = state.selects.some((s) => s.value === id || s.text.includes(short))
  const pressedMatch = state.pressedTexts.some((text) => text.includes(short))
  return {
    selectMatch,
    pressedMatch,
    positive: selectMatch || pressedMatch,
  }
}

function runSelectionProblems(state, expectedId, allIds) {
  const problems = []
  const own = runEvidence(state, expectedId)
  if (!own.positive)
    problems.push(
      `selected run ${shortRunId(expectedId)} is not observable in DOM (selected selects: ${state.selects
        .filter((s) => /selection|selected/i.test(s.text))
        .map((s) => s.value)
        .join(', ') || 'none'}; pressed: ${state.pressedTexts.slice(0, 8).join(' | ') || 'none'})`,
    )
  for (const other of allIds) {
    if (other === expectedId) continue
    const evidence = runEvidence(state, other)
    if (evidence.positive)
      problems.push(`different run ${shortRunId(other)} is selected instead of ${shortRunId(expectedId)}`)
  }
  return problems
}

function anyFixtureRunSelected(state, ids) {
  return ids.filter((id) => runEvidence(state, id).positive)
}

function checkedColumnNames(formState, columns) {
  const names = []
  for (const text of formState.checkedFeatures) {
    const direct = columns.find((column) => text === column || text.split(/\s+/).includes(column))
    if (direct && !names.includes(direct)) names.push(direct)
  }
  return names
}

function sameSet(left, right) {
  if (left.length !== right.length) return false
  const set = new Set(left)
  return right.every((item) => set.has(item))
}

const CATALOG_SEARCH_CASES = [
  { query: 'дерево', href: 'lab/tree' },
  { query: 'tree', href: 'lab/tree' },
  { query: 'свёртка', href: 'lab/l06' },
  { query: 'CNN', href: 'lab/l06' },
  { query: 'объяснимость', href: 'lab/l14' },
  { query: 'SHAP', href: 'lab/l14' },
  { query: 'L14', href: 'lab/l14' },
  { query: 'L15', href: 'lab/l15' },
]

async function checkExactRunScenario(cdp, baseUrl, fixture, expectedId, marker) {
  return createScenario(cdp, baseUrl, null, async (page) => {
    const ids = [fixture.oldId, fixture.newId]
    const target = `${fixture.route}?run=${encodeURIComponent(expectedId)}`
    const mark = api.mark()
    await page.goto(target)
    let calls = api.since(mark)
    let state = await page.snapshot()
    const checks = []
    const bad = forbiddenMessage(calls, target)
    checks.push({ ok: !bad, message: bad || '' })
    checks.push({
      ok: calls.some((c) => c.method === 'GET' && c.path === fixture.api),
      message: `${fixture.key}: expected GET ${fixture.api} to read run history`,
    })
    for (const message of runSelectionProblems(state, expectedId, ids))
      checks.push({ ok: false, message: `${fixture.key}: ${message}` })
    checks.push({
      ok: marker.test(state.mainText),
      message: `${fixture.key}: selected-run details do not match ${marker} (text="${state.mainText
        .slice(0, 320)
        .replace(/\s+/g, ' ')}")`,
    })
    checks.push({
      ok: !/Запуск не найден/i.test(state.mainText),
      message: `${fixture.key}: existing run is reported as missing`,
    })
    expectAll(checks, target)

    await page.reload()
    state = await page.snapshot()
    calls = api.since(mark)
    const f5Checks = []
    const badF5 = forbiddenMessage(calls, `F5 ${target}`)
    f5Checks.push({ ok: !badF5, message: badF5 || '' })
    for (const message of runSelectionProblems(state, expectedId, ids))
      f5Checks.push({ ok: false, message: `${fixture.key} after F5: ${message}` })
    f5Checks.push({
      ok: marker.test(state.mainText),
      message: `${fixture.key} after F5: selected-run details do not match ${marker}`,
    })
    f5Checks.push({
      ok: !/Запуск не найден/i.test(state.mainText),
      message: `${fixture.key} after F5: existing run is reported as missing`,
    })
    expectAll(f5Checks, `F5 ${target}`)
    return `${fixture.key}: exact old run ${shortRunId(expectedId)} selected before/after F5; calls: ${describeCalls(calls) || 'GET only'}`
  })
}

let api = null

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const results = []
const startedAt = new Date().toISOString()

async function test(id, title, fn) {
  if (opts.only && !id.includes(opts.only)) return false
  const t0 = Date.now()
  try {
    const detail = await fn()
    results.push({ id, title, ok: true, detail: detail || '', durationMs: Date.now() - t0 })
    console.log(`PASS ${id} — ${title}${detail ? ` (${detail})` : ''}`)
    return true
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    results.push({ id, title, ok: false, error: message, durationMs: Date.now() - t0 })
    console.log(`FAIL ${id} — ${title}`)
    console.log(`     ${message}`)
    return false
  }
}

async function runTest(testId, route, { expectContent, contentCheck, extraChecks } = {}) {
  return createScenario(cdp, baseUrl, null, async (page) => {
    const mark = api.mark()
    await page.goto(route)
    const calls = api.since(mark)
    let state = await page.snapshot()
    const checks = []
    const forbidden = forbiddenMessage(calls, `cold ${route}`)
    checks.push({ ok: !forbidden, message: forbidden || '' })
    if (expectContent) {
      const content = contentCheck ? contentCheck(state) : expectContent(state)
      if (content) checks.push({ ok: false, message: content })
    }
    if (extraChecks) checks.push(...extraChecks(state, calls))
    expectAll(checks, route)
    // F5 on the same URL must not trigger background train/jobs/generation either.
    await page.reload()
    state = await page.snapshot()
    const reloadCalls = api.since(mark)
    const f5Forbidden = forbiddenMessage(reloadCalls, `F5 ${route}`)
    const f5Checks = [{ ok: !f5Forbidden, message: f5Forbidden || '' }]
    if (expectContent) {
      const content = contentCheck ? contentCheck(state) : expectContent(state)
      if (content) f5Checks.push({ ok: false, message: `after F5: ${content}` })
    }
    expectAll(f5Checks, `F5 ${route}`)
    return `cold+F5, calls: ${describeCalls(calls) || 'read-only'}`
  })
}

function catalogCheck(state) {
  const problems = []
  if (!/Дерево решений/i.test(state.mainText))
    problems.push(`catalog does not list the tree topic "Дерево решений" (main text: "${state.mainText.slice(0, 260).replace(/\s+/g, ' ')}")`)
  if (/titanic|титаник/i.test(state.mainText)) problems.push('catalog unexpectedly mentions Titanic')
  const hasDirectTree = state.links.some((l) => /lab\/tree/.test(l.href)) || /\bL03\b/.test(state.mainText)
  if (!hasDirectTree) problems.push('catalog has no direct #lab/tree entry')
  return problems.join('; ')
}

function courseHomeCheck(state) {
  const problems = []
  if (state.title !== 'ML Studio — Курс МГУ') problems.push(`unexpected title: ${state.title}`)
  if (!state.pressedTexts.some((x) => /Курс МГУ/.test(x))) problems.push(`active nav is not Курс МГУ: ${JSON.stringify(state.pressedTexts)}`)
  if (state.pressedTexts.some((x) => /^Лаборатория$/.test(x))) problems.push('Лаборатория is still marked active at startup')
  if (state.dialogsOpen !== 0) problems.push(`unexpected open dialog at startup: ${state.dialogsOpen}`)
  if (!/Курс МГУ пока не установлен/.test(state.mainText)) problems.push('missing empty-course install hint')
  if (!/install-course\.bat/.test(state.mainText)) problems.push('missing install command hint')
  if (!/Подготовить материалы/.test(state.mainText)) problems.push('missing visible Подготовить материалы button')
  if (!/Каталог материалов/.test(state.mainText)) problems.push('missing visible Каталог материалов link')
  return problems.join('; ')
}

function practiceIrisCheck(state) {
  const problems = []
  if (/titanic|титаник/i.test(state.mainText)) problems.push('practice/iris substituted Titanic')
  const selected = selectedDatasetIds(state)
  if (selected.length) {
    if (!(selected.length === 1 && selected[0] === 'iris'))
      problems.push(`practice/iris selected dataset(s) ${selected.join(', ')} instead of iris`)
    if (!state.selects.some((s) => s.value === 'species_iris') && !stateHas(state, 'species_iris'))
      problems.push('practice/iris does not show its target column species_iris')
  } else if (!stateHas(state, 'Iris demo') || !stateHas(state, 'species_iris')) {
    problems.push('practice/iris does not identify Iris demo / species_iris')
  }
  return problems.join('; ')
}

function labTreeCheck(datasetId, datasetName) {
  return (state) => {
    const problems = []
    if (/titanic|титаник/i.test(state.mainText)) problems.push(`lab tree substituted Titanic for ${datasetId}`)
    const selected = selectedDatasetIds(state)
    if (selected.length) {
      if (!(selected.length === 1 && selected[0] === datasetId))
        problems.push(`lab tree selected dataset(s) ${selected.join(', ')} instead of ${datasetId}`)
    } else if (!stateHas(state, datasetName)) {
      problems.push(`lab tree does not show dataset ${datasetName}`)
    }
    if (!/Дерево решений|\btree\b/i.test(state.mainText || ''))
      problems.push(`lab tree does not present the tree algorithm (main text: "${state.mainText.slice(0, 260).replace(/\s+/g, ' ')}")`)
    return problems.join('; ')
  }
}

function savedContentCheck(spec) {
  return (state) => checkSavedIdentity(spec, state).join('; ')
}

function reportMarkerCheck(state) {
  const text = state.mainText
  const hasData = /Iris demo|species_iris|sepal_len|petal_len/.test(state.mainContent)
  const problems = []
  if (!hasData) problems.push('datasets/iris does not show Iris columns/details')
  if (/titanic|титаник/i.test(text)) problems.push('datasets/iris substituted Titanic')
  return problems.join('; ')
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

console.log('NAV-01/NAV-02 navigation regression check (isolated fixtures, no live server/storage)')

const chromePath = findChrome(opts.chrome)
if (!chromePath) {
  console.error(
    'Chromium/Chrome executable not found. Set CHROME_PATH (or --chrome) to a local Chrome/Chromium/Edge installation. No dependencies were installed.',
  )
  process.exit(2)
}
console.log(`Browser: ${chromePath}`)

let chromeHandle = null
let cdp = null
let viteHandle = null
let apiHandle = null
let baseUrl = ''
let exitCode = 1

try {
  apiHandle = await startApiStub()
  api = apiHandle
  const vitePort = await findFreePort(opts.port)
  viteHandle = await startVite(vitePort, apiHandle.port)
  baseUrl = `http://127.0.0.1:${vitePort}`
  console.log(`Vite dev server: ${baseUrl} -> fixture API 127.0.0.1:${apiHandle.port}`)
  // Fail fast with the real dev-server error if the frontend is mid-edit/broken.
  const mainRes = await fetch(`${baseUrl}/src/main.tsx`)
  if (!mainRes.ok) {
    const body = (await mainRes.text()).replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim()
    throw new Error(`Frontend main module does not compile in the Vite dev server (HTTP ${mainRes.status}): ${body.slice(0, 700)}`)
  }
  chromeHandle = await launchChrome(chromePath)
  console.log(`Chrome CDP: ${chromeHandle.browser} on 127.0.0.1:${chromeHandle.debugPort} (temp profile)`)
  cdp = await new CDP(chromeHandle.wsUrl).open()

  // --- Catalog / root ---
  await test('catalog:hash-lab', '#lab is a catalog with direct #lab/tree, no background work', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const mark = api.mark()
      await page.goto('#lab')
      const calls = api.since(mark)
      const state = await page.snapshot()
      expectAll(
        [
          { ok: !forbiddenMessage(calls, '#lab'), message: forbiddenMessage(calls, '#lab') || '' },
          { ok: !catalogCheck(state), message: catalogCheck(state) },
        ],
        '#lab',
      )
      await page.reload()
      const reloadCalls = api.since(mark)
      expect(!forbiddenMessage(reloadCalls, 'F5 #lab'), forbiddenMessage(reloadCalls, 'F5 #lab') || '')
      return `calls: ${describeCalls(calls) || 'read-only'}`
    })
  })

  await test('course:root', '/ opens the course list (empty-course hint), no background work or modal', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const mark = api.mark()
      await page.goto('')
      const calls = api.since(mark)
      const state = await page.snapshot()
      expectAll(
        [
          { ok: !forbiddenMessage(calls, '/'), message: forbiddenMessage(calls, '/') || '' },
          { ok: !courseHomeCheck(state), message: courseHomeCheck(state) },
          { ok: state.hash === '' || state.hash === '#course', message: `unexpected startup hash: ${state.hash}` },
          { ok: !calls.some((c) => /\/api\/live\//.test(c.path || '')), message: 'startup called live API' },
        ],
        '/',
      )
      return `hash="${state.hash}", calls: ${describeCalls(calls) || 'read-only'}`
    })
  })

  // --- Models views ---
  await test('view:models', '#models gives access to all saved types, no background work', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const mark = api.mark()
      await page.goto('#models')
      const state0 = await page.snapshot()
      const bad0 = forbiddenMessage(api.since(mark), '#models')
      expect(!bad0, bad0 || '')
      const { state, via } = await ensureSavedList(page)
      const missing = missingTargets(state)
      expect(
        !missing.length,
        `saved records missing from #models (via ${via}): ${missing.join(', ')}; text="${state.mainText.slice(0, 300).replace(/\s+/g, ' ')}"`,
      )
      expect(!state0.mainText.includes('Titanic'), '#models mentions Titanic')
      const bad1 = forbiddenMessage(api.since(mark), '#models -> saved list')
      expect(!bad1, bad1 || '')
      await page.reload()
      const bad2 = forbiddenMessage(api.since(mark), 'F5 #models')
      expect(!bad2, bad2 || '')
      return `saved list via ${via}, calls: ${describeCalls(api.since(mark)) || 'read-only'}`
    })
  })

  await test('view:models-view-saved', '#models?view=saved lists every saved record, no background work', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const mark = api.mark()
      await page.goto('#models?view=saved')
      const state = await page.snapshot()
      const bad = forbiddenMessage(api.since(mark), '#models?view=saved')
      expect(!bad, bad || '')
      const missing = missingTargets(state)
      expect(
        !missing.length,
        `saved records missing from #models?view=saved: ${missing.join(', ')}; text="${state.mainText.slice(0, 300).replace(/\s+/g, ' ')}"`,
      )
      await page.reload()
      const bad2 = forbiddenMessage(api.since(mark), 'F5 #models?view=saved')
      expect(!bad2, bad2 || '')
      return `calls: ${describeCalls(api.since(mark)) || 'read-only'}`
    })
  })

  await test('models:open-all-types', 'Every saved record opens #practice/saved/<id> via «Открыть» without background work', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const failures = []
      for (const spec of SAVED_SPECS) {
        const fixture = SAVED.find((m) => m.id === spec.id)
        const loadMark = api.mark()
        await page.goto('#models?view=saved')
        const stateBefore = await page.snapshot()
        const badLoad = forbiddenMessage(api.since(loadMark), `${spec.key}: models load`)
        if (badLoad) failures.push(badLoad)
        if (!stateHas(stateBefore, fixture.config.target))
          failures.push(`${spec.key}: record target "${fixture.config.target}" not found in #models?view=saved`)
        const mark = api.mark()
        const clicked = await page.clickOpenForMarker(
          fixture.config.target,
          SAVED.map((m) => m.config.target).filter((t) => t !== fixture.config.target),
        )
        if (!clicked.ok) {
          failures.push(`${spec.key}: no «Открыть» action in its row (actions: ${(clicked.actions || []).join(' | ').slice(0, 200)})`)
          continue
        }
        await page.waitForQuiet()
        const state = await page.snapshot()
        const calls = api.since(mark)
        if (clicked.href && !clicked.href.endsWith(`#practice/saved/${spec.id}`))
          failures.push(`${spec.key}: action href is "${clicked.href}", expected "#practice/saved/${spec.id}"`)
        if (state.hash !== `#practice/saved/${spec.id}`)
          failures.push(`${spec.key}: click opened "${state.hash}", expected "#practice/saved/${spec.id}"`)
        const forbidden = forbiddenMessage(calls, `open ${spec.key}`)
        if (forbidden) failures.push(forbidden)
        const contentErrors = checkSavedIdentity(spec, state)
        if (contentErrors.length) failures.push(`${spec.key}: ${contentErrors.join('; ')}`)
      }
      expectAll(failures.map((message) => ({ ok: false, message })), 'open from #models?view=saved')
      return `opened ${SAVED_SPECS.length} records`
    })
  })

  // --- Practice routes ---
  await test('view:practice', '#practice first visit (chooser or clean form), no background work', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const mark = api.mark()
      await page.goto('#practice')
      const state = await page.snapshot()
      const bad = forbiddenMessage(api.since(mark), '#practice')
      expect(!bad, bad || '')
      expect(state.mainText.trim().length > 0, '#practice rendered empty main area')
      expect(!/titanic|титаник/i.test(state.mainText), '#practice silently mentions/substitutes Titanic')
      const names = DATASETS.map((d) => d.name)
      const hints = /выбер|новая задача|своя таблица|загруз|pick|choose/i.test(state.mainText)
      expect(
        hints || names.some((name) => state.mainText.includes(name)),
        `#practice does not look like a table chooser/form (text: "${state.mainText.slice(0, 260).replace(/\s+/g, ' ')}")`,
      )
      await page.reload()
      const bad2 = forbiddenMessage(api.since(mark), 'F5 #practice')
      expect(!bad2, bad2 || '')
      return `selected: ${selectedDatasetIds(state).join(',') || 'chooser/none'}, calls: ${describeCalls(api.since(mark)) || 'read-only'}`
    })
  })

  await test('view:practice-iris', '#practice/iris opens own form on Iris, no background work', async () => {
    return runTest('practice-iris', '#practice/iris', { expectContent: true, contentCheck: practiceIrisCheck })
  })

  await test('view:practice-pilot-compare', '#practice/compare/iris cold+F5, no background train/jobs', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const mark = api.mark()
      await page.goto('#practice/compare/iris')
      const state = await page.snapshot()
      const problems = []
      const bad = forbiddenMessage(api.since(mark), 'cold #practice/compare/iris')
      if (bad) problems.push(bad)
      const selected = selectedDatasetIds(state)
      if (selected.length && !(selected.length === 1 && selected[0] === 'iris'))
        problems.push(`selected dataset(s) ${selected.join(', ')} instead of iris`)
      if (!/Iris demo|species_iris/.test(state.mainContent)) problems.push('Iris dataset is not shown')
      if (/titanic|титаник/i.test(state.mainText)) problems.push('mentions Titanic')
      expectAll(problems.map((message) => ({ ok: false, message })), '#practice/compare/iris')
      await page.reload()
      const bad2 = forbiddenMessage(api.since(mark), 'F5 #practice/compare/iris')
      expect(!bad2, bad2 || '')
      return `calls: ${describeCalls(api.since(mark)) || 'read-only'}`
    })
  })

  await test('view:practice-pilot-tune', '#practice/tune/iris cold+F5 creates no jobs/train', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const mark = api.mark()
      await page.goto('#practice/tune/iris')
      const state = await page.snapshot()
      const problems = []
      const bad = forbiddenMessage(api.since(mark), 'cold #practice/tune/iris')
      if (bad) problems.push(bad)
      const selected = selectedDatasetIds(state)
      if (selected.length && !(selected.length === 1 && selected[0] === 'iris'))
        problems.push(`selected dataset(s) ${selected.join(', ')} instead of iris`)
      if (!/Iris demo|species_iris/.test(state.mainContent)) problems.push('Iris dataset is not shown')
      if (/titanic|титаник/i.test(state.mainText)) problems.push('mentions Titanic')
      expectAll(problems.map((message) => ({ ok: false, message })), '#practice/tune/iris')
      await page.reload()
      const bad2 = forbiddenMessage(api.since(mark), 'F5 #practice/tune/iris')
      expect(!bad2, bad2 || '')
      return `calls: ${describeCalls(api.since(mark)) || 'read-only'}`
    })
  })

  // --- Lab classic routes ---
  await test('view:lab-tree', '#lab/tree direct route shows tree/Iris, no background train', async () => {
    return runTest('lab-tree', '#lab/tree', { expectContent: true, contentCheck: labTreeCheck('iris', 'Iris demo') })
  })

  await test('view:lab-tree-dataset-iris', '#lab/tree?dataset=iris honors dataset, no background train', async () => {
    return runTest('lab-tree-iris', '#lab/tree?dataset=iris', {
      expectContent: true,
      contentCheck: labTreeCheck('iris', 'Iris demo'),
    })
  })

  await test('view:lab-tree-dataset-wine', '#lab/tree?dataset=wine honors non-default dataset, no background train', async () => {
    return runTest('lab-tree-wine', '#lab/tree?dataset=wine', {
      expectContent: true,
      contentCheck: labTreeCheck('wine', 'Wine demo'),
    })
  })

  // --- Datasets ---
  await test('view:datasets-iris', '#datasets/iris shows Iris details without background train', async () => {
    return runTest('datasets-iris', '#datasets/iris', { expectContent: true, contentCheck: reportMarkerCheck })
  })

  // --- Unified saved record view: all types ---
  for (const spec of SAVED_SPECS) {
    await test(`saved:${spec.key}`, `#practice/saved/${spec.key} (${spec.label}) opens read-only, cold+F5`, async () => {
      return createScenario(cdp, baseUrl, null, async (page) => {
        const mark = api.mark()
        await page.goto(`#practice/saved/${spec.id}`)
        const state = await page.snapshot()
        const calls = api.since(mark)
        const errors = [...checkSavedCalls(spec, calls, mark), ...checkSavedIdentity(spec, state)]
        expectAll(errors.map((message) => ({ ok: false, message })), `#practice/saved/${spec.key}`)
        await page.reload()
        const state2 = await page.snapshot()
        const calls2 = api.since(mark)
        const errors2 = [...checkSavedCalls(spec, calls2, mark), ...checkSavedIdentity(spec, state2).map((m) => `after F5: ${m}`)]
        expectAll(errors2.map((message) => ({ ok: false, message })), `F5 #practice/saved/${spec.key}`)
        return `cold+F5, calls: ${describeCalls(calls) || 'GET only'}`
      })
    })
  }

  // --- Unknown / missing data ---
  await test('unknown:saved-id', '#practice/saved/<unknown> explains missing record, no fallback/train', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const mark = api.mark()
      await page.goto(`#practice/saved/${IDS.unknown}`)
      const state = await page.snapshot()
      const calls = api.since(mark)
      const checks = []
      const bad = forbiddenMessage(calls, 'unknown saved id')
      checks.push({ ok: !bad, message: bad || '' })
      checks.push(explainMissing(state, MODEL_SUBJECT, 'unknown saved id'))
      checks.push({
        ok: hasReturnLink(state),
        message: 'unknown saved id has no return link/button to models/catalog',
      })
      checks.push({
        ok: selectedDatasetIds(state).filter((id) => AVAILABLE_DATASET_IDS.has(id)).length === 0,
        message: `unknown saved id rendered a form with dataset ${selectedDatasetIds(state).join(', ')}`,
      })
      expectAll(checks, 'unknown saved id')
      await page.reload()
      const bad2 = forbiddenMessage(api.since(mark), 'F5 unknown saved id')
      expect(!bad2, bad2 || '')
      return `calls: ${describeCalls(calls) || 'read-only'}`
    })
  })

  await test('unknown:practice-dataset', '#practice/<unknown> explains missing dataset, no fallback/train', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const mark = api.mark()
      await page.goto('#practice/no_such_table.csv')
      const state = await page.snapshot()
      const calls = api.since(mark)
      const checks = []
      const bad = forbiddenMessage(calls, 'unknown practice dataset')
      checks.push({ ok: !bad, message: bad || '' })
      checks.push(explainMissing(state, DATA_SUBJECT, 'unknown practice dataset'))
      checks.push({
        ok: selectedDatasetIds(state).filter((id) => AVAILABLE_DATASET_IDS.has(id)).length === 0,
        message: `unknown practice dataset fell back to form dataset(s) ${selectedDatasetIds(state).join(', ')}`,
      })
      expectAll(checks, 'unknown practice dataset')
      return `calls: ${describeCalls(calls) || 'read-only'}`
    })
  })

  await test('unknown:datasets-id', '#datasets/<unknown> explains missing dataset, no fallback/train', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const mark = api.mark()
      await page.goto('#datasets/no_such_table.csv')
      const state = await page.snapshot()
      const calls = api.since(mark)
      const checks = []
      const bad = forbiddenMessage(calls, 'unknown datasets id')
      checks.push({ ok: !bad, message: bad || '' })
      checks.push(explainMissing(state, DATA_SUBJECT, 'unknown datasets route'))
      checks.push({
        ok: !state.mainText.includes('churn_clients') && !state.mainText.includes('species_iris'),
        message: 'unknown datasets route rendered details of a different dataset',
      })
      checks.push({ ok: hasReturnLink(state), message: 'unknown datasets route has no way back' })
      expectAll(checks, 'unknown datasets route')
      return `calls: ${describeCalls(calls) || 'read-only'}`
    })
  })

  await test('unknown:lab-tool', '#lab/<unknown> explains unknown tool, no kNN fallback/train', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const mark = api.mark()
      await page.goto('#lab/no-such-tool')
      const state = await page.snapshot()
      const calls = api.since(mark)
      const checks = []
      const bad = forbiddenMessage(calls, 'unknown lab tool')
      checks.push({ ok: !bad, message: bad || '' })
      checks.push(explainMissing(state, /(инструмент|раздел|маршрут|страниц|адрес|tool|route|page)/i, 'unknown lab tool'))
      checks.push({
        ok: selectedDatasetIds(state).filter((id) => AVAILABLE_DATASET_IDS.has(id)).length === 0,
        message: `unknown lab tool fell back to dataset ${selectedDatasetIds(state).join(', ')}`,
      })
      checks.push({
        ok: !/Метод k-ближайших соседей/i.test(state.mainText),
        message: 'unknown lab tool silently opened k-NN',
      })
      expectAll(checks, 'unknown lab tool')
      return `calls: ${describeCalls(calls) || 'read-only'}`
    })
  })

  await test('missing:lab-dataset', '#lab/tree?dataset=<missing> validates data, no fallback/train', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const mark = api.mark()
      await page.goto(`#lab/tree?dataset=${encodeURIComponent(UNKNOWN_DATASET_ID)}`)
      const state = await page.snapshot()
      const calls = api.since(mark)
      const checks = []
      const bad = forbiddenMessage(calls, 'lab missing dataset')
      checks.push({ ok: !bad, message: bad || '' })
      checks.push(explainMissing(state, DATA_SUBJECT, 'lab missing dataset'))
      checks.push({
        ok: selectedDatasetIds(state).filter((id) => AVAILABLE_DATASET_IDS.has(id)).length === 0,
        message: `lab missing dataset fell back to dataset ${selectedDatasetIds(state).join(', ')}`,
      })
      checks.push({ ok: hasReturnLink(state), message: 'lab missing dataset has no way back' })
      expectAll(checks, 'lab missing dataset')
      await page.reload()
      const bad2 = forbiddenMessage(api.since(mark), 'F5 lab missing dataset')
      expect(!bad2, bad2 || '')
      return `calls: ${describeCalls(calls) || 'read-only'}`
    })
  })

  // --- Explicit classic training ---
  await test('train:explicit-classic', 'Explicit training on #lab/tree?dataset=iris produces exactly one train, F5 does not retrain', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const mark = api.mark()
      await page.goto('#lab/tree?dataset=iris')
      const before = api.since(mark)
      const preForbidden = forbiddenMessage(before, 'before explicit click')
      const clicked = await page.clickTrainButton()
      expect(
        clicked.ok,
        `no enabled training button found (buttons: ${(clicked.buttons || []).join(' | ').slice(0, 400)})`,
      )
      // Wait for the UI to leave its busy state and show the result metrics.
      let state = null
      const deadline = Date.now() + 10000
      while (Date.now() < deadline) {
        await page.waitForQuiet(350, 5000)
        state = await page.snapshot()
        if (/Accuracy|F1|R²|MAE|RMSE|Точность|Верных ответов/i.test(state.mainText)) break
        await sleep(100)
      }
      const calls = api.since(mark)
      const trains = calls.filter((c) => c.method === 'POST' && c.path === '/api/train')
      const jobs = calls.filter((c) => c.method === 'POST' && (c.path === '/api/jobs' || c.path.startsWith('/api/jobs/')))
      const checks = []
      checks.push({
        ok: !preForbidden,
        message: preForbidden || '',
      })
      checks.push({
        ok: trains.length === 1,
        message: `expected exactly 1 POST /api/train after explicit click (including cold load), got ${trains.length}; all calls: ${describeCalls(calls) || 'none'}`,
      })
      checks.push({
        ok: jobs.length === 0,
        message: `classic training created jobs: ${describeCalls(jobs)}`,
      })
      if (trains.length) {
        const body = trains[0].body || {}
        checks.push({
          ok: body.algorithm === 'tree' && body.dataset === 'iris',
          message: `train request used algorithm=${body.algorithm}, dataset=${body.dataset}; expected tree/iris`,
        })
      }
      checks.push({
        ok: Boolean(state) && /Accuracy|F1|R²|MAE|RMSE|Точность|Верных ответов/i.test(state.mainText),
        message: `result metrics were not rendered after training (text: "${(state?.mainText || '').slice(0, 260).replace(/\s+/g, ' ')}")`,
      })
      expectAll(checks, 'explicit classic training')

      // F5 after an explicit run must not silently retrain and must restore the result.
      const f5Mark = api.mark()
      await page.reload()
      const f5Calls = api.since(f5Mark)
      const f5Bad = forbiddenMessage(f5Calls, 'F5 after explicit classic training')
      expect(!f5Bad, f5Bad || '')
      const f5State = await page.snapshot()
      expect(
        /Accuracy|F1|R²|MAE|RMSE|Точность|Верных ответов/i.test(f5State.mainText),
        `F5 after explicit training lost the restored result (text: "${f5State.mainText.slice(0, 260).replace(/\s+/g, ' ')}")`,
      )
      return `explicit button "${clicked.text}", 1 train (${trains[0]?.body?.algorithm}/${trains[0]?.body?.dataset}), F5 restored from run; calls: ${describeCalls(calls)}`
    })
  })

  // --- In-app history: Back / Forward / transitions ---
  await test('history:back-forward', 'Transitions, Back and Forward across sections restore views with zero background work', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const mark = api.mark()
      await page.goto('#lab')
      const steps = [
        { hash: '#models?view=saved', marker: SAVED[0].config.target },
        { hash: '#practice', marker: null },
        { hash: '#practice/iris', marker: 'species_iris' },
        { hash: '#datasets/iris', marker: 'species_iris' },
        { hash: '#lab/tree?dataset=iris', marker: 'Дерево решений' },
        { hash: `#practice/saved/${IDS.comparison}`, marker: MARKERS.comparisonImportance },
      ]
      const visited = [{ hash: '#lab', marker: 'Дерево решений' }]
      for (const step of steps) {
        await page.setHash(step.hash)
        const state = await page.snapshot()
        const bad = forbiddenMessage(api.since(mark), `transition to ${step.hash}`)
        expect(!bad, bad || '')
        expect(state.hash === step.hash, `hash should be ${step.hash}, got ${state.hash}`)
        if (step.marker) {
          const ok = step.marker === 'Дерево решений' ? state.mainText.includes(step.marker) : stateHas(state, step.marker)
          expect(ok, `content marker "${step.marker}" not visible at ${step.hash}`)
        }
        visited.push(step)
      }
      // Go Back through every previous view.
      for (let i = visited.length - 2; i >= 0; i--) {
        await page.evaluate(() => history.back())
        await page.waitForQuiet()
        const state = await page.snapshot()
        const bad = forbiddenMessage(api.since(mark), `Back to ${visited[i].hash}`)
        expect(!bad, bad || '')
        expect(state.hash === visited[i].hash, `Back expected ${visited[i].hash}, got ${state.hash}`)
        if (visited[i].marker) {
          const ok =
            visited[i].marker === 'Дерево решений'
              ? state.mainText.includes(visited[i].marker)
              : stateHas(state, visited[i].marker)
          expect(ok, `Back to ${visited[i].hash} did not restore content marker "${visited[i].marker}" (text: "${state.mainText.slice(0, 220).replace(/\s+/g, ' ')}")`)
        }
      }
      // Forward to the first following view.
      await page.evaluate(() => history.forward())
      await page.waitForQuiet()
      const forwardState = await page.snapshot()
      const badF = forbiddenMessage(api.since(mark), 'Forward')
      expect(!badF, badF || '')
      expect(forwardState.hash === steps[0].hash, `Forward expected ${steps[0].hash}, got ${forwardState.hash}`)
      expect(stateHas(forwardState, steps[0].marker), `Forward did not restore saved list marker "${steps[0].marker}"`)
      return `calls: ${describeCalls(api.since(mark)) || 'read-only'}`
    })
  })

  // --- NAV-04/06: exact run selection, catalog search, drafts, journal, widths ---
  await test('catalog:search-esc-focus', 'Catalog search understands task/tool queries; Esc and reset restore catalogue and focus', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const mark = api.mark()
      await page.goto('#lab')
      const badInit = forbiddenMessage(api.since(mark), '#lab search')
      const failures = []
      if (badInit) failures.push(badInit)
      for (const item of CATALOG_SEARCH_CASES) {
        const set = await page.setSearchValue(item.query, 'main')
        if (!set.ok) {
          failures.push(`no catalog search input for query "${item.query}"`)
          break
        }
        await sleep(120)
        const state = await page.snapshot()
        if (!state.links.some((l) => l.href.includes(item.href)))
          failures.push(
            `query "${item.query}" has no result link containing "${item.href}" (lab links: ${state.links
              .map((l) => l.href)
              .filter((h) => h.startsWith('#lab'))
              .slice(0, 16)
              .join(', ')})`,
          )
        if (/Ничего не найдено/i.test(state.mainText))
          failures.push(`query "${item.query}" unexpectedly reports no results`)
      }
      // Escape clears a non-empty query and keeps/restores focus in the search field.
      await page.setSearchValue('дерево', 'main')
      await sleep(100)
      await page.pressKey('Escape', 'Escape', 27)
      await sleep(140)
      let state = await page.snapshot()
      if (
        !state.activeElement ||
        !/search/i.test(state.activeElement.type || '') ||
        state.activeElement.value !== ''
      )
        failures.push(
          `Escape did not clear the catalog query keeping focus in search input (active=${JSON.stringify(state.activeElement)})`,
        )
      if (
        !state.links.some((l) => l.href.includes('lab/knn')) ||
        !state.links.some((l) => l.href.includes('lab/tree'))
      )
        failures.push('Escape did not restore the full catalog')
      // Empty state and «Сбросить фильтры» returns focus to the search input.
      await page.setSearchValue('zzzz_no_such_tool_987', 'main')
      await sleep(140)
      state = await page.snapshot()
      if (!/Ничего не найдено/i.test(state.mainText))
        failures.push('empty catalog search shows no "Ничего не найдено" state')
      const reset = await page.clickByText('Сбросить фильтры', 'i')
      if (!reset.ok) failures.push('no "Сбросить фильтры" action in empty catalog state')
      await sleep(160)
      state = await page.snapshot()
      if (
        !state.activeElement ||
        !/search/i.test(state.activeElement.type || '') ||
        state.activeElement.value !== ''
      )
        failures.push(
          `reset filters did not clear query and return focus to search input (active=${JSON.stringify(state.activeElement)})`,
        )
      if (!state.links.some((l) => l.href.includes('lab/tree')))
        failures.push('reset filters did not restore the tree entry')
      const bad = forbiddenMessage(api.since(mark), 'catalog search interaction')
      if (bad) failures.push(bad)
      expectAll(failures.map((message) => ({ ok: false, message })), 'catalog search')
      return `${CATALOG_SEARCH_CASES.length} queries + Esc/focus + reset/focus`
    })
  })

  await test('lab:header-search-esc-focus', 'Shared laboratory header opens catalog search; Esc closes and returns focus to trigger', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const mark = api.mark()
      await page.goto('#lab/tree?dataset=iris')
      const failures = []
      const bad0 = forbiddenMessage(api.since(mark), 'lab tree before shared search')
      if (bad0) failures.push(bad0)
      const open = await page.clickByText('^Все инструменты$', 'i')
      if (!open.ok) {
        failures.push('shared laboratory header has no visible "Все инструменты" search trigger')
      } else {
        await sleep(140)
        let state = await page.snapshot()
        if (!state.visibleDialogs.some((text) => /Все инструменты|Поиск/i.test(text)))
          failures.push('shared header search dialog did not open')
        if (
          !state.activeElement ||
          state.activeElement.tag !== 'INPUT' ||
          !/поиск/i.test(`${state.activeElement.ariaLabel} ${state.activeElement.placeholder}`)
        )
          failures.push(
            `opening shared header search did not move focus to search input (active=${JSON.stringify(state.activeElement)})`,
          )
        const set = await page.setSearchValue('дерево', 'dialog')
        if (!set.ok) failures.push('search input not found inside shared header dialog')
        await sleep(140)
        state = await page.snapshot()
        if (!state.links.some((l) => l.href.includes('lab/tree')))
          failures.push('shared header search for "дерево" has no #lab/tree result')
        // Esc: either closes immediately, or first clears query keeping focus; final Esc closes.
        await page.pressKey('Escape', 'Escape', 27)
        await sleep(140)
        state = await page.snapshot()
        if (state.visibleDialogs.length > 0) {
          if (
            !state.activeElement ||
            !/search/i.test(state.activeElement.type || '') ||
            state.activeElement.value !== ''
          )
            failures.push(
              `first Escape neither closed the dialog nor cleared query while keeping focus (active=${JSON.stringify(state.activeElement)})`,
            )
          await page.pressKey('Escape', 'Escape', 27)
          await sleep(160)
          state = await page.snapshot()
        }
        if (state.visibleDialogs.length > 0)
          failures.push('Escape did not close shared header search dialog')
        if (
          !state.activeElement ||
          state.activeElement.tag !== 'BUTTON' ||
          !/Все инструменты/i.test(state.activeElement.text)
        )
          failures.push(
            `focus did not return to the header search trigger after Escape (active=${JSON.stringify(state.activeElement)})`,
          )
        // Reopen, search and follow the result without background work.
        const reopen = await page.clickByText('^Все инструменты$', 'i')
        if (!reopen.ok) failures.push('could not reopen shared header search')
        else {
          await sleep(140)
          await page.setSearchValue('дерево', 'dialog')
          await sleep(140)
          const follow = await page.clickDialogLink('lab/tree')
          if (!follow.ok)
            failures.push(`could not follow #lab/tree from shared search results (${follow.reason || 'not found'})`)
          else {
            await page.waitForQuiet()
            state = await page.snapshot()
            if (state.visibleDialogs.length > 0)
              failures.push('shared search dialog stayed open after choosing a result')
            if (!state.hash.includes('lab/tree'))
              failures.push(`shared search result opened "${state.hash}" instead of #lab/tree`)
          }
        }
      }
      const bad = forbiddenMessage(api.since(mark), 'shared header search')
      if (bad) failures.push(bad)
      expectAll(failures.map((message) => ({ ok: false, message })), 'shared header search')
      return `focus, Esc and result navigation ok; calls: ${describeCalls(api.since(mark)) || 'read-only'}`
    })
  })

  const cnnFixture = RUN_SELECTION_FIXTURES.find((item) => item.key === 'cnn')
  const loraFixture = RUN_SELECTION_FIXTURES.find((item) => item.key === 'lora')
  const cartFixture = RUN_SELECTION_FIXTURES.find((item) => item.key === 'cartpole')

  await test('runs:cnn-exact-f5', 'Two CNN runs: ?run= selects the older exact run and survives F5', async () => {
    return checkExactRunScenario(cdp, baseUrl, cnnFixture, CNN_OLD_ID, /Seed:\s*7/i)
  })

  await test('runs:lora-exact-f5', 'Two LoRA runs: ?run= selects the older exact run and survives F5', async () => {
    return checkExactRunScenario(cdp, baseUrl, loraFixture, LORA_OLD_ID, /seed\s*11/i)
  })

  await test('runs:cartpole-exact-f5', 'Two CartPole runs: ?run= selects the older exact run and survives F5', async () => {
    return checkExactRunScenario(cdp, baseUrl, cartFixture, CART_OLD_ID, /CEM/i)
  })

  await test('runs:missing-query', 'Unknown ?run= in CNN/LoRA/CartPole reports honest error and substitutes no run (cold+F5)', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const failures = []
      for (const fixture of RUN_SELECTION_FIXTURES) {
        const ids = [fixture.oldId, fixture.newId]
        const target = `${fixture.route}?run=${encodeURIComponent(MISSING_RUN_ID)}`
        const mark = api.mark()
        await page.goto(target)
        let state = await page.snapshot()
        let calls = api.since(mark)
        const bad = forbiddenMessage(calls, target)
        if (bad) failures.push(bad)
        let text = `${state.mainText} ${state.alerts.join(' ')}`
        if (!(/не\s+найд|отсутств|недоступ/i.test(text) && /запуск/i.test(text)))
          failures.push(
            `${fixture.key}: no honest missing-run error (text="${text.slice(0, 280).replace(/\s+/g, ' ')}")`,
          )
        if (!state.alerts.some((alert) => /запуск/i.test(alert) || /не\s+найд/i.test(alert)))
          failures.push(`${fixture.key}: missing-run error is not exposed as a visible alert`)
        const selected = anyFixtureRunSelected(state, ids)
        if (selected.length)
          failures.push(
            `${fixture.key}: missing run silently selected another run (${selected.map(shortRunId).join(', ')})`,
          )
        await page.reload()
        state = await page.snapshot()
        calls = api.since(mark)
        const badF5 = forbiddenMessage(calls, `F5 ${target}`)
        if (badF5) failures.push(badF5)
        text = `${state.mainText} ${state.alerts.join(' ')}`
        if (!(/не\s+найд|отсутств|недоступ/i.test(text) && /запуск/i.test(text)))
          failures.push(`${fixture.key}: missing-run error disappeared after F5`)
        const selectedF5 = anyFixtureRunSelected(state, ids)
        if (selectedF5.length)
          failures.push(
            `${fixture.key}: after F5 missing run selected another run (${selectedF5.map(shortRunId).join(', ')})`,
          )
      }
      expectAll(failures.map((message) => ({ ok: false, message })), 'missing ?run=')
      return `${RUN_SELECTION_FIXTURES.length} labs, cold+F5`
    })
  })

  await test('journal:experiments-all-saved', 'General journal reads /api/experiments, lists every saved model and exact lab-run links', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const mark = api.mark()
      await page.goto('#models')
      let state = await page.snapshot()
      let calls = api.since(mark)
      const failures = []
      const bad = forbiddenMessage(calls, '#models journal')
      if (bad) failures.push(bad)
      if (!calls.some((c) => c.method === 'GET' && c.path === '/api/experiments'))
        failures.push('general journal did not request GET /api/experiments')
      const missing = missingTargets(state)
      if (missing.length)
        failures.push(
          `general journal is missing saved models: ${missing.join(', ')} (text="${state.mainText.slice(0, 300).replace(/\s+/g, ' ')}")`,
        )
      for (const fixture of RUN_SELECTION_FIXTURES) {
        const expected = `${fixture.route}?run=${fixture.oldId}`
        if (!state.links.some((l) => l.href === expected))
          failures.push(`general journal has no exact link to ${expected}`)
      }
      if (!stateHas(state, 'CNN · MNIST · seed 7'))
        failures.push('general journal did not render lab run entries returned by /api/experiments')
      await page.reload()
      state = await page.snapshot()
      calls = api.since(mark)
      const badF5 = forbiddenMessage(calls, 'F5 #models journal')
      if (badF5) failures.push(badF5)
      if (missingTargets(state).length)
        failures.push(`after F5 general journal lost saved models: ${missingTargets(state).join(', ')}`)
      expectAll(failures.map((message) => ({ ok: false, message })), 'general journal')
      return `${SAVED.length} saved models + lab run entries, exact links; calls: ${describeCalls(calls) || 'GET only'}`
    })
  })

  await test('practice:transfer-draft-modes-f5', 'Tree→Iris transfer keeps exactly two features through compare/tune, journal return, F5, Back/Forward', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const mark = api.mark()
      const failures = []
      const irisColumns = DATASETS.find((d) => d.id === 'iris').columns
      const expectedFeatures = ['petal_len', 'petal_wid']
      const flight = async (context) => {
        const bad = forbiddenMessage(api.since(mark), context)
        if (bad) failures.push(bad)
      }
      await page.goto('#lab/tree?dataset=iris')
      let state = await page.snapshot()
      await flight('tree page before transfer')
      const setX = await page.setSelectByLabel('^Признак X$', expectedFeatures[0])
      if (!setX.ok)
        failures.push(
          `could not choose tree X feature (${JSON.stringify(setX).slice(0, 260)})`,
        )
      const setY = await page.setSelectByLabel('^Признак Y$', expectedFeatures[1])
      if (!setY.ok)
        failures.push(
          `could not choose tree Y feature (${JSON.stringify(setY).slice(0, 260)})`,
        )
      const treeReady = await page.waitFor(
        (xValue, yValue) => {
          const read = (label) => {
            const select = document.querySelector(`select[aria-label="${label}"]`)
            return select ? select.value : ''
          }
          return read('Признак X') === xValue && read('Признак Y') === yValue
        },
        expectedFeatures[0],
        expectedFeatures[1],
      )
      if (!treeReady) failures.push('tree form did not commit both chosen X/Y features before transfer')
      await sleep(100)
      const transfer = await page.clickByText('^В практикум$', 'i')
      if (!transfer.ok) {
        failures.push(
          `no "В практикум" transfer button in tree page (actions: ${state.clickables
            .filter((t) => /практик|перенос/i.test(t))
            .join(' | ')})`,
        )
      } else {
        await page.waitFor(() => {
          const norm = (s) => (s || '').replace(/\s+/g, ' ').trim()
          const button = [...document.querySelectorAll('button')].find(
            (el) =>
              /^Перенести в практикум$/i.test(norm(el.innerText)) &&
              el.getBoundingClientRect().width > 0,
          )
          return location.hash.includes('practice/new?from=tree') && Boolean(button)
        })
        await page.waitForQuiet()
        state = await page.snapshot()
        if (!state.hash.includes('practice/new') || !state.hash.includes('from=tree'))
          failures.push(
            `tree transfer opened "${state.hash}", expected #practice/new?from=tree`,
          )
        await flight('transfer pending view')
        const pendingText = `${state.mainText} ${state.mainContent}`
        for (const feature of expectedFeatures)
          if (!pendingText.includes(feature))
            failures.push(`transfer confirmation does not mention chosen feature "${feature}"`)
        if (!pendingText.includes('species_iris'))
          failures.push('transfer confirmation does not mention target species_iris')
        if (!/(отличи|не перенос|критерий|подготовк)/i.test(pendingText))
          failures.push('transfer confirmation does not explain preparation/criterion differences')
        const apply = await page.clickByText('^Перенести в практикум$', 'i')
        if (!apply.ok) {
          failures.push(
            `no "Перенести в практикум" button (actions: ${state.clickables
              .filter((t) => /перенос|практик/i.test(t))
              .join(' | ')})`,
          )
        } else {
          await page.waitFor(() => {
            const tabs = [...document.querySelectorAll('[role="tab"]')].filter(
              (el) => el.getBoundingClientRect().width > 0 && /Данные/i.test(el.innerText || ''),
            )
            return (
              location.hash === '#practice/iris' &&
              tabs.length > 0 &&
              Boolean(document.getElementById('practice-field-dataset'))
            )
          })
          await page.waitForQuiet()
          state = await page.snapshot()
          if (!/^#practice\/iris$/.test(state.hash))
            failures.push(`transfer apply opened "${state.hash}", expected #practice/iris`)
          await flight('after transfer apply')
          const visibleTab = (source) => {
            const re = new RegExp(source, 'i')
            const norm = (s) => (s || '').replace(/\s+/g, ' ').trim()
            return [...document.querySelectorAll('[role="tab"]')].some((el) => {
              const r = el.getBoundingClientRect()
              const style = window.getComputedStyle(el)
              return (
                r.width > 0 &&
                r.height > 0 &&
                style.visibility !== 'hidden' &&
                style.display !== 'none' &&
                re.test(norm(el.innerText || ''))
              )
            })
          }
          const activeTab = (source) => {
            const re = new RegExp(source, 'i')
            const norm = (s) => (s || '').replace(/\s+/g, ' ').trim()
            const active = [...document.querySelectorAll('[role="tab"]')].find(
              (el) => el.getAttribute('aria-selected') === 'true',
            )
            return Boolean(active && re.test(norm(active.innerText || '')))
          }
          const decideStep = async (pattern, readyFn, readyArg) => {
            const ready = await page.waitFor(visibleTab, pattern)
            if (!ready)
              return { ok: false, reason: `step tab "${pattern}" is not rendered`, pattern }
            const clicked = await page.clickTab(pattern)
            if (!clicked.ok) return clicked
            await page.waitFor(activeTab, pattern)
            await page.waitFor(readyFn, readyArg)
            return clicked
          }
          const inspectSteps = async () => {
            const dataTab = await decideStep(
              'Данные',
              () =>
                Boolean(
                  document.getElementById('practice-field-dataset') &&
                    document.getElementById('practice-field-target'),
                ),
              null,
            )
            const data = await page.readFormState()
            const prepTab = await decideStep(
              'Подготовка',
              () =>
                Boolean(
                  document.getElementById('practice-field-features') &&
                    document.getElementById('practice-field-interactions'),
                ),
              null,
            )
            const prep = await page.readFormState()
            const trainTab = await decideStep(
              'Обучение',
              () => {
                const group = document.querySelector('[role="group"][aria-label="Режим практикума"]')
                return Boolean(group && group.getBoundingClientRect().width > 0)
              },
              null,
            )
            const train = await page.readFormState()
            if (!dataTab.ok || !prepTab.ok || !trainTab.ok)
              failures.push(
                `practice step tabs missing (${JSON.stringify({ data: dataTab, prep: prepTab, train: trainTab }).slice(0, 320)})`,
              )
            return { data, prep, train, checked: checkedColumnNames(prep, irisColumns) }
          }
          let steps = await inspectSteps()
          if (!steps.data.selects.some((s) => s.value === 'iris'))
            failures.push('transferred form did not open Iris dataset')
          if (!steps.data.selects.some((s) => s.value === 'species_iris'))
            failures.push('transferred form lost target species_iris')
          if (!steps.train.selects.some((s) => s.value === 'tree'))
            failures.push('transferred form did not select tree estimator')
          if (!steps.train.pressedButtons.some((t) => /Одна модель/i.test(t)))
            failures.push('transferred form is not in plain single-model mode')
          if (!sameSet(steps.checked, expectedFeatures))
            failures.push(
              `transferred features are [${steps.checked.join(', ')}], expected exactly [${expectedFeatures.join(', ')}]`,
            )
          if (
            /titanic|титаник/i.test(
              `${steps.data.mainText} ${steps.prep.mainText} ${steps.train.mainText}`,
            )
          )
            failures.push('transferred form substituted/mixes Titanic')
          if (!/Из лаборатории|Перенесено/i.test(state.mainText))
            failures.push('applied transfer notice is not visible')

          const modeButtonReady = (source) =>
            page.waitFor(
              (label) => {
                const re = new RegExp(label, 'i')
                const norm = (s) => (s || '').replace(/\s+/g, ' ').trim()
                const group = document.querySelector('[role="group"][aria-label="Режим практикума"]')
                if (!group) return false
                const rect = group.getBoundingClientRect()
                if (rect.width === 0 || rect.height === 0) return false
                const button = [...group.querySelectorAll('button')].find((el) => {
                  const r = el.getBoundingClientRect()
                  const style = window.getComputedStyle(el)
                  return (
                    r.width > 0 &&
                    r.height > 0 &&
                    style.visibility !== 'hidden' &&
                    style.display !== 'none' &&
                    !el.disabled &&
                    re.test(norm(el.innerText || ''))
                  )
                })
                return Boolean(button)
              },
              source,
            )
          const tuneReadyBeforeCompare = await modeButtonReady('Сравнение моделей')
          if (!tuneReadyBeforeCompare)
            failures.push('compare mode control is not rendered/enabled before switching')
          const toCompare = await page.clickGroupButton('Режим практикума', 'Сравнение моделей')
          if (!toCompare.ok) {
            failures.push(`no compare mode button (${JSON.stringify(toCompare).slice(0, 240)})`)
          } else {
            const compareApplied = await page.waitFor(() => {
              const button = [...document.querySelectorAll('[aria-label="Режим практикума"] button')].find(
                (el) => /Сравнение/i.test(el.innerText || ''),
              )
              return (
                location.hash.includes('practice/compare/iris') &&
                Boolean(button && button.getAttribute('aria-pressed') === 'true')
              )
            })
            if (!compareApplied)
              failures.push('compare mode did not reach rendered/active state')
            await page.waitForQuiet()
            state = await page.snapshot()
            if (!state.hash.includes('practice/compare/iris'))
              failures.push(`compare mode did not update hash, got "${state.hash}"`)
            steps = await inspectSteps()
            if (!sameSet(steps.checked, expectedFeatures))
              failures.push(`compare mode lost transferred features: [${steps.checked.join(', ')}]`)
            if (!steps.data.selects.some((s) => s.value === 'species_iris'))
              failures.push('compare mode lost target species_iris')
            if (!steps.train.pressedButtons.some((t) => /Сравнение/i.test(t)))
              failures.push('compare mode button is not active')
            const folds = await page.setSelectByLabel('Разбиения', '3')
            if (!folds.ok)
              failures.push(`could not change compare folds (${JSON.stringify(folds).slice(0, 240)})`)
            else
              await page.waitFor(
                () => document.getElementById('practice-field-cv-folds')?.value === '3',
              )

            const tuneReady = await modeButtonReady('^Подбор$')
            if (!tuneReady)
              failures.push('tune mode control is not rendered/enabled before switching')
            const toTune = await page.clickGroupButton('Режим практикума', '^Подбор$')
            if (!toTune.ok) {
              failures.push(`no tune mode button (${JSON.stringify(toTune).slice(0, 240)})`)
            } else {
              const tuneApplied = await page.waitFor(() => {
                const button = [
                  ...document.querySelectorAll('[aria-label="Режим практикума"] button'),
                ].find((el) => /Подбор/i.test(el.innerText || ''))
                return (
                  location.hash.includes('practice/tune/iris') &&
                  Boolean(button && button.getAttribute('aria-pressed') === 'true')
                )
              })
              if (!tuneApplied) failures.push('tune mode did not reach rendered/active state')
              await page.waitForQuiet()
              state = await page.snapshot()
              if (!state.hash.includes('practice/tune/iris'))
                failures.push(`tune mode did not update hash, got "${state.hash}"`)
              steps = await inspectSteps()
              if (!sameSet(steps.checked, expectedFeatures))
                failures.push(`tune mode lost transferred features: [${steps.checked.join(', ')}]`)
              if (!steps.data.selects.some((s) => s.value === 'species_iris'))
                failures.push('tune mode lost target species_iris')
              if (!steps.train.pressedButtons.some((t) => /Подбор/i.test(t)))
                failures.push('tune mode button is not active')
              if (
                !steps.train.selects.some(
                  (s) => s.value === 'optuna' || /метод поиска/i.test(s.parent),
                ) &&
                !/Optuna|Метод поиска|Попыт/i.test(
                  `${steps.train.mainText} ${steps.train.selects.map((s) => s.text).join(' ')}`,
                )
              )
                failures.push('tune mode options are not visible')
              await flight('after compare/tune switch')

              await page.setHash('#models')
              const journalReady = await page.waitFor(
                (target) => {
                  const main = document.querySelector('main')
                  return Boolean(
                    main &&
                      main.querySelector('.saved-models') &&
                      (main.textContent || '').includes(target),
                  )
                },
                SAVED[0].config.target,
              )
              if (!journalReady) failures.push('journal did not render after leaving draft')
              await page.waitForQuiet()
              const journalState = await page.snapshot()
              if (missingTargets(journalState).length)
                failures.push('journal lost saved model entries during draft flow')
              await flight('journal visit during draft flow')
              const toPractice = await page.clickSelector('header nav a[href="#practice"]')
              if (!toPractice.ok) failures.push('header link to #practice not found')
              const practiceReturned = await page.waitFor(() => {
                const tabs = [...document.querySelectorAll('[role="tab"]')].filter(
                  (el) => el.getBoundingClientRect().width > 0 && /Данные/i.test(el.innerText || ''),
                )
                return (
                  /^#practice(?:\/tune\/iris)?$/.test(location.hash) &&
                  tabs.length > 0 &&
                  Boolean(document.getElementById('practice-field-dataset'))
                )
              })
              if (!practiceReturned)
                failures.push('practice form did not render after returning via header')
              await page.waitForQuiet()
              state = await page.snapshot()
              if (!/^#practice(?:\/tune\/iris)?$/.test(state.hash))
                failures.push(`header practice link opened "${state.hash}"`)
              steps = await inspectSteps()
              if (!sameSet(steps.checked, expectedFeatures))
                failures.push(`returning from journal lost two-feature draft: [${steps.checked.join(', ')}]`)
              if (!steps.data.selects.some((s) => s.value === 'species_iris'))
                failures.push('returning from journal lost target species_iris')
              if (!steps.train.pressedButtons.some((t) => /Подбор/i.test(t)))
                failures.push('returning from journal lost tune mode')
              if (
                /titanic|титаник/i.test(
                  `${steps.data.mainText} ${steps.prep.mainText} ${steps.train.mainText}`,
                )
              )
                failures.push('returning from journal fell back to Titanic')
              await flight('after journal return')

              await page.reload()
              const afterReloadReady = await page.waitFor(() => {
                const tabs = [...document.querySelectorAll('[role="tab"]')].filter(
                  (el) => el.getBoundingClientRect().width > 0 && /Данные/i.test(el.innerText || ''),
                )
                return tabs.length > 0 && Boolean(document.getElementById('practice-field-dataset'))
              })
              if (!afterReloadReady)
                failures.push('practice form did not render after F5')
              await page.waitForQuiet()
              await sleep(80)
              state = await page.snapshot()
              await flight('after F5 of draft')
              steps = await inspectSteps()
              if (!sameSet(steps.checked, expectedFeatures))
                failures.push(`F5 lost two-feature draft: [${steps.checked.join(', ')}]`)
              if (!steps.data.selects.some((s) => s.value === 'species_iris'))
                failures.push('F5 lost target species_iris')
              if (!steps.train.pressedButtons.some((t) => /Подбор/i.test(t)))
                failures.push('F5 lost tune mode')
              if (
                /titanic|титаник/i.test(
                  `${steps.data.mainText} ${steps.prep.mainText} ${steps.train.mainText}`,
                )
              )
                failures.push('F5 fell back to Titanic')
              if (!state.hash.includes('practice'))
                failures.push(`F5 unexpectedly changed hash to "${state.hash}"`)

              await page.evaluate(() => history.back())
              const backReady = await page.waitFor(
                (target) => {
                  const main = document.querySelector('main')
                  return Boolean(
                    location.hash.includes('models') &&
                      main &&
                      main.querySelector('.saved-models') &&
                      (main.textContent || '').includes(target),
                  )
                },
                SAVED[0].config.target,
              )
              if (!backReady) failures.push('Back did not render the journal after F5')
              await page.waitForQuiet()
              let historyState = await page.snapshot()
              if (!historyState.hash.includes('models'))
                failures.push(`Back after F5 expected journal, got "${historyState.hash}"`)
              await page.evaluate(() => history.forward())
              const forwardReady = await page.waitFor(() => {
                const tabs = [...document.querySelectorAll('[role="tab"]')].filter(
                  (el) => el.getBoundingClientRect().width > 0 && /Данные/i.test(el.innerText || ''),
                )
                return (
                  location.hash.includes('practice') &&
                  tabs.length > 0 &&
                  Boolean(document.getElementById('practice-field-dataset'))
                )
              })
              if (!forwardReady) failures.push('Forward did not render the practice draft')
              await page.waitForQuiet()
              await sleep(80)
              historyState = await page.snapshot()
              if (!historyState.hash.includes('practice'))
                failures.push(`Forward after F5 expected practice, got "${historyState.hash}"`)
              steps = await inspectSteps()
              if (!sameSet(steps.checked, expectedFeatures))
                failures.push(`Forward lost two-feature draft: [${steps.checked.join(', ')}]`)
              if (!steps.train.pressedButtons.some((t) => /Подбор/i.test(t)))
                failures.push('Forward lost tune mode')
              await flight('after Back/Forward')
            }
          }
        }
      }
      expectAll(failures.map((message) => ({ ok: false, message })), 'Iris transfer/draft')
      return `Iris transfer + compare/tune + F5 + Back/Forward, exactly 2 features; calls: ${describeCalls(api.since(mark)) || 'GET only'}`
    })
  })

  // --- NAV-05: named task on unavailable table and missing task ID ---
  await test('task:unavailable-table', 'Named task on unavailable table: name/clear warning, no training, explicit copy to suitable table only', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const task = TASKS[0]
      const source = DATASETS.find((d) => d.id === TASK_TABLE_ID)
      const target = DATASETS.find((d) => d.id === TASK_COPY_TABLE_ID)
      const failures = []
      const mark = api.mark()
      const expectNoTraining = (context) => {
        const calls = api.since(mark)
        const trains = calls.filter(
          (c) =>
            c.method === 'POST' &&
            (c.path === '/api/train' ||
              c.path === '/api/jobs' ||
              c.path.startsWith('/api/jobs/') ||
              c.path === '/api/explain' ||
              c.path === '/api/query'),
        )
        if (trains.length) failures.push(`${context}: training/jobs started — ${describeCalls(trains)}`)
      }
      const path = `#practice/task/${encodeURIComponent(task.id)}`
      await page.goto(path)
      const loaded = await page.waitFor(
        (taskId, taskName) => {
          const name = document.getElementById('practice-field-task-name')
          const warning = [...document.querySelectorAll('[role="alert"]')].some((el) =>
            /недоступ|файл не найден/i.test(el.innerText || ''),
          )
          return Boolean(
            location.hash.includes(`practice/task/${taskId}`) && name && name.value === taskName && warning,
          )
        },
        task.id,
        task.name,
      )
      await page.waitForQuiet()
      let state = await page.snapshot()
      let calls = api.since(mark)
      const forbiddenOpen = forbiddenMessage(calls, 'open named task unavailable table')
      if (forbiddenOpen) failures.push(forbiddenOpen)
      if (!loaded)
        failures.push(
          `named task did not load with its name and unavailable-table warning (hash="${state.hash}", inputs=${JSON.stringify(state.inputValues)}, alert=${JSON.stringify(state.alerts)})`,
        )
      if (!state.inputValues.includes(task.name))
        failures.push(`task name "${task.name}" is not shown in the task form`)
      const selectedValues = state.selects.map((s) => s.value)
      if (!selectedValues.includes(TASK_TABLE_ID))
        failures.push(
          `task form did not keep source table ${TASK_TABLE_ID} selected (selected: ${selectedValues.join(', ')})`,
        )
      if (selectedValues.includes(TASK_COPY_TABLE_ID))
        failures.push('task silently switched to the suitable copy table')
      const openedText = `${state.mainText} ${state.alerts.join(' ')}`
      if (!/недоступ|файл не найден/i.test(openedText))
        failures.push('no clear unavailable-table explanation in the task view')
      if (!openedText.includes(source.name) && !openedText.includes(source.id))
        failures.push('unavailable-table explanation does not name the source table')
      if (!/нельзя/i.test(openedText) || !/обучени/i.test(openedText))
        failures.push('unavailable-table explanation does not say training is blocked')
      if (!state.alerts.some((text) => /недоступ|файл не найден/i.test(text)))
        failures.push('unavailable-table warning is not exposed as a visible alert')
      if (/titanic|титаник/i.test(openedText))
        failures.push('unavailable task silently mentions Titanic')

      // F5 must keep the same task and unavailable source table without any background work.
      await page.reload()
      await page.waitFor(
        (taskId, taskName) => {
          const name = document.getElementById('practice-field-task-name')
          return (
            location.hash.includes(`practice/task/${taskId}`) &&
            Boolean(name && name.value === taskName)
          )
        },
        task.id,
        task.name,
      )
      await page.waitForQuiet()
      state = await page.snapshot()
      const forbiddenF5 = forbiddenMessage(api.since(mark), 'F5 unavailable task')
      if (forbiddenF5) failures.push(forbiddenF5)
      if (!state.inputValues.includes(task.name))
        failures.push('F5 lost the named task')
      if (!state.selects.some((s) => s.value === TASK_TABLE_ID))
        failures.push('F5 substituted another table for the unavailable task')
      if (!/недоступ|файл не найден/i.test(`${state.mainText} ${state.alerts.join(' ')}`))
        failures.push('F5 lost the unavailable-table warning')

      // Training step must be blocked for the unavailable table.
      const trainTab = await page.clickTab('Обучение')
      if (!trainTab.ok) failures.push('no training step in named task form')
      else {
        const trainButton = await page.waitFor(() => {
          const button = document.querySelector('main button.train')
          return button ? { disabled: button.disabled, text: (button.innerText || '').trim() } : null
        })
        if (!trainButton) failures.push('no training button in the task training step')
        else {
          if (!trainButton.disabled)
            failures.push(
              `training button "${trainButton.text}" is enabled for unavailable table`,
            )
          await page.evaluate(() => {
            const button = document.querySelector('main button.train')
            if (button) button.click()
          })
          await sleep(120)
          expectNoTraining('after clicking blocked training button')
        }
      }
      if (!api.since(mark).some((c) => c.method === 'GET' && c.path === `/api/tasks/${task.id}`))
        failures.push('task view did not read GET /api/tasks/<id>')
      if (api.since(mark).some((c) => c.method === 'POST' && c.path === '/api/tasks'))
        failures.push('a copy task was created without explicit copy confirmation')
      if (api.since(mark).some((c) => c.method === 'PUT' || c.method === 'DELETE'))
        failures.push('source task was modified while merely opening/copy-previewing')

      // Only an explicit choice in the copy selector opens the copy preview; source stays selected until then.
      const pickCopy = await page.setSelectByLabel('Создать копию задачи', TASK_COPY_TABLE_ID)
      if (!pickCopy.ok) {
        failures.push(
          `no explicit copy-table selector for named task (${JSON.stringify(pickCopy).slice(0, 300)})`,
        )
      } else {
        const copyPreviewReady = await page.waitFor(
          (targetId) => {
            const main = document.querySelector('main')
            const text = (main?.innerText || '').replace(/\s+/g, ' ')
            return (
              location.hash.includes('practice/task/') &&
              location.hash.includes(`dataset=${encodeURIComponent(targetId)}`) &&
              /Копия задачи/i.test(text) &&
              /Создать копию задачи/i.test(text)
            )
          },
          TASK_COPY_TABLE_ID,
        )
        await page.waitForQuiet()
        state = await page.snapshot()
        calls = api.since(mark)
        const forbiddenPreview = forbiddenMessage(calls, 'copy preview before explicit create')
        if (forbiddenPreview) failures.push(forbiddenPreview)
        if (!copyPreviewReady)
          failures.push(
            `explicit copy selector did not open copy preview (hash="${state.hash}", text="${state.mainText.slice(0, 260).replace(/\s+/g, ' ')}")`,
          )
        const copyPreviewText = state.mainText
        if (!copyPreviewText.includes(task.name) || !copyPreviewText.includes(target.name))
          failures.push('copy preview does not name the original task and suitable table')
        if (!/Исходная задача останется без изменений/i.test(copyPreviewText))
          failures.push('copy preview does not state that the original task stays unchanged')
        if (!/обучение не запускается/i.test(copyPreviewText))
          failures.push('copy preview does not state that no training is started')
        if (!state.inputValues.some((v) => v.includes(task.name) && v.includes(target.name)))
          failures.push('copy preview default name does not include original task and table names')
        if (calls.some((c) => c.method === 'POST' && c.path === '/api/tasks'))
          failures.push('copy task was created before pressing the explicit create button')
        if (calls.some((c) => c.method === 'PUT' || c.method === 'DELETE'))
          failures.push('source task was modified by opening the copy preview')
        if (copyPreviewReady) {
          const create = await page.clickByText('^Создать копию задачи$', 'i')
          if (!create.ok) failures.push('no explicit "Создать копию задачи" button')
          else {
            const createdReady = await page.waitFor(
              (originalTaskName, targetId, sourceTaskId) => {
                const name = document.getElementById('practice-field-task-name')
                const dataset = document.getElementById('practice-field-dataset')
                return Boolean(
                  location.hash.includes('practice/task/') &&
                    !location.hash.includes(`practice/task/${sourceTaskId}`) &&
                    name &&
                    name.value.includes(originalTaskName) &&
                    dataset &&
                    dataset.value === targetId,
                )
              },
              task.name,
              TASK_COPY_TABLE_ID,
              task.id,
            )
            await page.waitForQuiet()
            state = await page.snapshot()
            calls = api.since(mark)
            const creates = calls.filter((c) => c.method === 'POST' && c.path === '/api/tasks')
            if (creates.length !== 1)
              failures.push(`expected exactly 1 explicit POST /api/tasks, got ${creates.length}`)
            else {
              const body = creates[0].body || {}
              const createdName = typeof body.name === 'string' ? body.name : ''
              const createdCfg = body.config || {}
              if (!createdName.includes(task.name) || !createdName.includes(target.name))
                failures.push(`created copy name "${createdName}" lacks original task/table names`)
              if (createdCfg.dataset !== TASK_COPY_TABLE_ID)
                failures.push(`created copy uses dataset "${createdCfg.dataset}", expected ${TASK_COPY_TABLE_ID}`)
              if (createdCfg.target !== 'churn_task')
                failures.push(`created copy lost target churn_task (got "${createdCfg.target}")`)
              if (!sameSet(createdCfg.features || [], task.config.features))
                failures.push(
                  `created copy features [${(createdCfg.features || []).join(', ')}] differ from task [${task.config.features.join(', ')}]`,
                )
            }
            if (calls.some((c) => c.method === 'PUT' || c.method === 'DELETE'))
              failures.push('creating a copy modified/deleted the original task')
            expectNoTraining('during explicit copy creation')
            if (!createdReady)
              failures.push(
                `after explicit copy creation the new task did not open on ${target.name} with copy name (hash="${state.hash}", inputs=${JSON.stringify(state.inputValues)}, datasets=${state.selects
                  .map((s) => s.value)
                  .join(',')})`,
              )
            if (!state.inputValues.some((v) => v.includes(task.name) && v.includes(target.name)))
              failures.push('created copy task name is not shown after creation')
            if (state.selects.some((s) => s.value === TASK_TABLE_ID))
              failures.push('created copy still points at the unavailable source table')
            if (!state.selects.some((s) => s.value === TASK_COPY_TABLE_ID))
              failures.push('created copy did not open on the suitable target table')
          }
        }
      }
      expectAll(failures.map((message) => ({ ok: false, message })), 'unavailable named task/copy')
      return `name + warning + F5, blocked training, explicit copy only; calls: ${describeCalls(api.since(mark)) || 'GET only'}`
    })
  })

  await test('task:missing-id', 'Missing named task ID shows clear not-found, substitutes no task/draft and starts nothing', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const failures = []
      const mark = api.mark()
      const path = `#practice/task/${encodeURIComponent(MISSING_TASK_ID)}`
      const waitMissing = () =>
        page.waitFor(
          (missingId, existingName) => {
            const main = document.querySelector('main')
            const text = (main?.innerText || '').replace(/\s+/g, ' ')
            return (
              location.hash.includes(`practice/task/${missingId}`) &&
              /Задача не найдена/i.test(text) &&
              !text.includes(existingName)
            )
          },
          MISSING_TASK_ID,
          TASKS[0].name,
        )
      await page.goto(path)
      await waitMissing()
      await page.waitForQuiet()
      let state = await page.snapshot()
      let calls = api.since(mark)
      const badOpen = forbiddenMessage(calls, 'open missing named task')
      if (badOpen) failures.push(badOpen)
      const text = `${state.mainText} ${state.alerts.join(' ')}`
      if (!/Задача не найдена/i.test(state.mainText))
        failures.push(`missing task lacks clear "Задача не найдена" heading (text: "${text.slice(0, 280).replace(/\s+/g, ' ')}")`)
      if (!/Подстановка другой задачи или черновика не выполняется/i.test(text))
        failures.push('missing task does not explicitly say another task/draft is not substituted')
      if (!state.alerts.some((alert) => /не найдена/i.test(alert) && /подстановка/i.test(alert)))
        failures.push('missing-task explanation is not a visible alert')
      if (state.mainText.includes(TASKS[0].name) || state.inputValues.includes(TASKS[0].name))
        failures.push('missing task ID silently substituted the existing unavailable task')
      if (selectedDatasetIds(state).length > 0 || state.inputValues.some((v) => v === TASK_TABLE_ID || v === TASK_COPY_TABLE_ID))
        failures.push('missing task rendered a dataset/task form with substituted table')
      if (state.selects.length > 0)
        failures.push(`missing task unexpectedly rendered selects: ${state.selects.map((s) => s.value).join(', ')}`)
      if (!state.links.some((l) => l.href === '#practice/tasks'))
        failures.push('missing task has no link back to task list "#practice/tasks"')
      if (!state.links.some((l) => l.href === '#practice/new'))
        failures.push('missing task has no link to create a new task "#practice/new"')
      const taskReads = calls.filter(
        (c) => c.method === 'GET' && c.path === `/api/tasks/${MISSING_TASK_ID}`,
      )
      if (taskReads.length !== 1 || taskReads[0].status !== 404)
        failures.push(
          `expected one 404 read of GET /api/tasks/${MISSING_TASK_ID}, got ${JSON.stringify(taskReads.map((r) => r.status))}`,
        )
      if (calls.some((c) => c.method !== 'GET' && c.method !== 'HEAD' && !(c.method === 'POST' && c.path === '/api/profile')))
        failures.push('opening missing task triggered a mutating request')

      await page.reload()
      await waitMissing()
      await page.waitForQuiet()
      state = await page.snapshot()
      calls = api.since(mark)
      const badF5 = forbiddenMessage(calls, 'F5 missing named task')
      if (badF5) failures.push(badF5)
      if (!/Задача не найдена/i.test(state.mainText))
        failures.push('F5 missing task lost clear not-found message')
      if (!/Подстановка другой задачи или черновика не выполняется/i.test(`${state.mainText} ${state.alerts.join(' ')}`))
        failures.push('F5 missing task lost no-substitution explanation')
      if (state.mainText.includes(TASKS[0].name) || state.selects.length > 0)
        failures.push('F5 missing task substituted another task/table')
      const missingTrain = api.since(mark).filter((c) => c.method === 'POST' && c.path === '/api/train')
      if (missingTrain.length) failures.push('missing task started training')
      expectAll(failures.map((message) => ({ ok: false, message })), 'missing named task')
      return `404 + clear not-found/no-substitution before and after F5; calls: ${describeCalls(calls) || 'GET only'}`
    })
  })

  await test('run:late-train-response', 'Late POST /api/train after leaving to journal keeps #models, applies no report and leaves tree button active', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const failures = []
      const mark = api.mark()
      const treePath = '#lab/tree?dataset=iris'
      await page.goto(treePath)
      const treeReady = await page.waitFor(() => {
        const select = document.querySelector('select[aria-label="Датасет"]')
        const button = document.querySelector('main button.train')
        return Boolean(
          select && select.value === 'iris' && button && !button.disabled && /Обучить/i.test(button.innerText || ''),
        )
      })
      if (!treeReady) {
        failures.push('tree/iris did not render an enabled training button before the test')
        expectAll(failures.map((message) => ({ ok: false, message })), 'late train response')
      }
      const beforeTrain = await page.snapshot()

      // Hold the explicit POST /api/train in the stub until the journal is fully visible.
      const hold = api.armTrainHold()
      const clicked = await page.clickTrainButton()
      if (!clicked.ok) {
        failures.push('no enabled "Обучить модель" button in tree/iris')
      } else {
        const started = await Promise.race([
          hold.started.then(() => true),
          sleep(6000).then(() => false),
        ])
        if (!started) failures.push('explicit training did not send POST /api/train to the stub')
        else {
          // Leave for #models while the request is still pending. Do not use
          // waitForQuiet here: the held request intentionally stays in flight.
          const toJournal = await page.clickSelector('header nav a[href="#models"]')
          if (!toJournal.ok) failures.push('no header link to #models to leave pending tree training')
          const journalReady = await page.waitFor(
            (savedMarker) => {
              const main = document.querySelector('main')
              const text = main?.innerText || ''
              return (
                location.hash === '#models' &&
                Boolean(document.querySelector('.saved-models')) &&
                text.includes(savedMarker) &&
                !/Загружаем журнал/i.test(text)
              )
            },
            SAVED[0].config.target,
          )
          if (!journalReady)
            failures.push('journal did not finish loading while POST /api/train was still pending')
          let state = await page.snapshot()
          if (state.hash !== '#models')
            failures.push(`leaving pending tree training opened "${state.hash}" instead of #models`)
          if (!state.mainContent.includes(SAVED[0].config.target))
            failures.push('journal content was not visible before releasing the delayed train response')

          // Only now return the delayed response through the held Promise.
          hold.release()
          const released = await (async () => {
            const deadline = Date.now() + 8000
            while (Date.now() < deadline) {
              if (
                api.log.some(
                  (entry) =>
                    entry.method === 'POST' &&
                    entry.path === '/api/train' &&
                    entry.status === 200,
                )
              )
                return true
              await sleep(50)
            }
            return false
          })()
          if (!released) failures.push('delayed POST /api/train response was not delivered after release')
          await page.waitForQuiet()
          await sleep(180)
          state = await page.snapshot()
          if (state.hash !== '#models')
            failures.push(
              `late POST /api/train response changed URL from #models to "${state.hash}"`,
            )
          if (!state.mainContent.includes(SAVED[0].config.target) || state.selects.some((s) => s.value === 'iris'))
            failures.push('late POST /api/train response replaced the journal with the tree report/form')

          // Explicitly return to the tree after the late response: the form must
          // be usable and the delayed report must not be applied there.
          await page.setHash(treePath)
          const treeBack = await page.waitFor(() => {
            const select = document.querySelector('select[aria-label="Датасет"]')
            const button = document.querySelector('main button.train')
            return Boolean(
              location.hash === '#lab/tree?dataset=iris' &&
                select &&
                select.value === 'iris' &&
                button,
            )
          })
          await page.waitForQuiet()
          await sleep(120)
          state = await page.snapshot()
          if (!treeBack || state.hash !== treePath)
            failures.push(`returning to tree opened "${state.hash}" instead of ${treePath}`)
          const buttonState = await page.evaluate(() => {
            const button = document.querySelector('main button.train')
            return button
              ? {
                  disabled: Boolean(button.disabled),
                  text: (button.innerText || '').replace(/\s+/g, ' ').trim(),
                }
              : null
          })
          if (!buttonState) failures.push('training button missing after returning to the tree')
          else {
            if (buttonState.disabled)
              failures.push(
                `training button is still disabled/busy after returning to the tree (text="${buttonState.text}")`,
              )
            if (!/Обучить модель/i.test(buttonState.text))
              failures.push(`training button has unexpected busy/error text "${buttonState.text}"`)
          }
          const applied = await page.evaluate(() => {
            const main = document.querySelector('main')
            const text = main?.innerText || ''
            return {
              canvas: Boolean(main?.querySelector('canvas')),
              scores: Boolean(main?.querySelector('.scores')),
              metricWords: /Accuracy|F1 macro|Верных ответов/i.test(text),
            }
          })
          if (applied.canvas || applied.scores || applied.metricWords)
            failures.push(
              `late report was applied to the tree after returning (canvas=${applied.canvas}, scores=${applied.scores}, metricWords=${applied.metricWords})`,
            )
          const trains = api.since(mark).filter(
            (entry) => entry.method === 'POST' && entry.path === '/api/train',
          )
          if (trains.length !== 1)
            failures.push(`expected exactly 1 held POST /api/train, got ${trains.length}`)
        }
      }
      expectAll(failures.map((message) => ({ ok: false, message })), 'late train response')
      return `held train -> #models -> released; URL stayed #models and tree button active without foreign report`
    })
  })

  await test('journal:job-to-saved', 'Job journal → My models shows all saved models without clearing; tuning filter, report and back return preserve saved source', async () => {
    return createScenario(cdp, baseUrl, null, async (page) => {
      const failures = []
      const mark = api.mark()
      const savedTargets = SAVED.map((model) => model.config.target)
      const tuningTarget = 'amount_orders'
      const otherTargets = savedTargets.filter((target) => target !== tuningTarget)
      const journalUi = () =>
        page.evaluate(() => {
          const norm = (s) => (s || '').replace(/\s+/g, ' ').trim()
          const main = document.querySelector('main')
          const root = document.querySelector('.saved-models')
          const sourceLabel = [...document.querySelectorAll('main label')].find((label) =>
            /^Источник$/i.test(norm(label.innerText)),
          )
          const sourceSelect = sourceLabel ? document.getElementById(sourceLabel.htmlFor) : null
          const cards = [...document.querySelectorAll('main .saved-models__card')].filter((card) => {
            const rect = card.getBoundingClientRect()
            const style = window.getComputedStyle(card)
            return (
              rect.width > 0 &&
              rect.height > 0 &&
              style.visibility !== 'hidden' &&
              style.display !== 'none'
            )
          })
          return {
            hash: location.hash,
            text: (main?.innerText || '').slice(0, 40000),
            content: (main?.textContent || '').slice(0, 120000),
            loading: /Загружаем журнал|Загружаем задачи/i.test(main?.innerText || ''),
            view: root ? root.getAttribute('data-view') : null,
            mode: norm(document.querySelector('.saved-models__mode')?.innerText || ''),
            source: sourceSelect ? sourceSelect.value : null,
            sourceText: sourceSelect
              ? norm(sourceSelect.selectedOptions?.[0]?.textContent || '')
              : '',
            jobCards: document.querySelectorAll('main [data-source="job"]').length,
            neuralCards: document.querySelectorAll('main [data-source="neural"]').length,
            visibleCards: cards.map((card) => norm(card.innerText || card.textContent || '')),
          }
        })
      const waitForModelsPage = () =>
        page.waitFor(() => {
          const norm = (s) => (s || '').replace(/\s+/g, ' ').trim()
          const main = document.querySelector('main')
          const root = document.querySelector('.saved-models')
          const label = [...document.querySelectorAll('main label')].find((item) =>
            /^Источник$/i.test(norm(item.innerText)),
          )
          const select = label ? document.getElementById(label.htmlFor) : null
          return Boolean(
            location.hash.includes('models') &&
              root &&
              main &&
              select &&
              !/Загружаем журнал/i.test(main.innerText || ''),
          )
        })
      const checkNoForeignSources = (ui, context) => {
        if (ui.jobCards > 0 || ui.neuralCards > 0)
          failures.push(
            `${context}: job/neural entries leaked into saved models (job=${ui.jobCards}, neural=${ui.neuralCards})`,
          )
        const cardsText = ui.visibleCards.join(' ')
        if (/CNN\s*·\s*MNIST|LoRA\s*·|CartPole\s*·/.test(cardsText))
          failures.push(`${context}: lab run records leaked into saved models`)
      }

      // Start from the job-filtered journal.
      await page.goto('#models?source=job')
      const jobReady = await page.waitFor(() => {
        const norm = (s) => (s || '').replace(/\s+/g, ' ').trim()
        const main = document.querySelector('main')
        const root = document.querySelector('.saved-models')
        const label = [...document.querySelectorAll('main label')].find((item) =>
          /^Источник$/i.test(norm(item.innerText)),
        )
        const select = label ? document.getElementById(label.htmlFor) : null
        return Boolean(
          location.hash.includes('models?source=job') &&
            root &&
            main &&
            select &&
            select.value === 'job' &&
            !/Загружаем журнал/i.test(main.innerText || ''),
        )
      })
      let ui = await journalUi()
      if (!jobReady || ui.source !== 'job' || !ui.hash.includes('source=job'))
        failures.push(
          `job journal did not open with source=job selected (hash="${ui.hash}", source=${ui.source}, loading=${ui.loading})`,
        )
      const badJob = forbiddenMessage(api.since(mark), 'open #models?source=job')
      if (badJob) failures.push(badJob)

      // «Мои модели» must reset the inherited job filter and show all saved models.
      const toSaved = await page.clickByText('^Мои модели$', 'i')
      if (!toSaved.ok) failures.push('no visible "Мои модели" link in job journal')
      else {
        const savedReady = await page.waitFor(() => {
          const norm = (s) => (s || '').replace(/\s+/g, ' ').trim()
          const main = document.querySelector('main')
          const root = document.querySelector('.saved-models')
          const label = [...document.querySelectorAll('main label')].find((item) =>
            /^Источник$/i.test(norm(item.innerText)),
          )
          const select = label ? document.getElementById(label.htmlFor) : null
          return Boolean(
            location.hash === '#models?view=saved' &&
              root &&
              root.getAttribute('data-view') === 'saved' &&
              main &&
              select &&
              !/Загружаем журнал/i.test(main.innerText || ''),
          )
        })
        ui = await journalUi()
        if (!savedReady)
          failures.push(
            `"Мои модели" did not open #models?view=saved (hash="${ui.hash}", view=${ui.view}, loading=${ui.loading})`,
          )
        if (ui.hash !== '#models?view=saved')
          failures.push(`saved models URL is "${ui.hash}", expected #models?view=saved`)
        if (ui.view !== 'saved' || !/Мои модели/i.test(ui.mode))
          failures.push(`saved models view not active (view=${ui.view}, mode="${ui.mode}")`)
        if (ui.source !== 'all')
          failures.push(`saved models inherited source filter "${ui.source}" instead of all`)
        const cardsText = ui.visibleCards.join(' ')
        const missing = savedTargets.filter((target) => !cardsText.includes(target))
        if (missing.length || ui.visibleCards.length !== SAVED.length)
          failures.push(
            `saved models are not all visible without clearing filters: visible=${ui.visibleCards.length}/${SAVED.length}, missing targets: ${missing.join(', ')}, source=${ui.source}`,
          )
        checkNoForeignSources(ui, 'saved models default')
        const badSaved = forbiddenMessage(api.since(mark), 'job -> My models')
        if (badSaved) failures.push(badSaved)

        // Choosing «Подбор» (tuning) shows the saved tuning model only.
        const picked = await page.setSelectByLabel('^Источник$', 'tuning')
        if (!picked.ok)
          failures.push(
            `could not choose source "Подбор" (tuning): ${JSON.stringify(picked).slice(0, 320)}`,
          )
        else {
          const tuningReady = await page.waitFor(() => {
            const norm = (s) => (s || '').replace(/\s+/g, ' ').trim()
            const main = document.querySelector('main')
            const label = [...document.querySelectorAll('main label')].find((item) =>
              /^Источник$/i.test(norm(item.innerText)),
            )
            const select = label ? document.getElementById(label.htmlFor) : null
            const cards = [...document.querySelectorAll('main .saved-models__card')].filter((card) => {
              const rect = card.getBoundingClientRect()
              return rect.width > 0 && rect.height > 0
            })
            return Boolean(
              select &&
                select.value === 'tuning' &&
                cards.length === 1 &&
                cards.some((card) => (card.innerText || '').includes('amount_orders')),
            )
          })
          ui = await journalUi()
          if (!tuningReady)
            failures.push(
              `tuning source did not show the saved tuning model amount_orders (visible=${ui.visibleCards.length}, source=${ui.source})`,
            )
          if (ui.source !== 'tuning' || !/Подбор/i.test(ui.sourceText))
            failures.push(`source "Подбор" is not selected (value=${ui.source}, text="${ui.sourceText}")`)
          const filteredCards = ui.visibleCards.join(' ')
          if (ui.visibleCards.length !== 1 || !filteredCards.includes(tuningTarget))
            failures.push(
              `tuning filter returned ${ui.visibleCards.length} cards without saved tuning model "${tuningTarget}"`,
            )
          const leaked = otherTargets.filter((target) => filteredCards.includes(target))
          if (leaked.length)
            failures.push(`tuning filter leaks non-tuning saved models: ${leaked.join(', ')}`)
          checkNoForeignSources(ui, 'saved models tuning filter')
          const badFilter = forbiddenMessage(api.since(mark), 'tuning source filter')
          if (badFilter) failures.push(badFilter)

          // Open the saved tuning report.
          const reportMark = api.mark()
          const openTuning = await page.clickOpenForMarker(tuningTarget, otherTargets)
          if (!openTuning.ok)
            failures.push(
              `no "Открыть" action on saved tuning model "${tuningTarget}"`,
            )
          else {
            const reportReady = await page.waitFor(
              (reportId, marker) => {
                const main = document.querySelector('main')
                return (
                  location.hash === `#practice/saved/${reportId}` &&
                  Boolean(main?.textContent?.includes(marker))
                )
              },
              IDS.tuning,
              MARKERS.tuningPreview,
            )
            const reportCalls = api.since(reportMark)
            const reportRead = reportCalls.some(
              (call) =>
                call.method === 'GET' &&
                [
                  `/api/report/${IDS.tuning}`,
                  `/api/runs/${IDS.tuning}`,
                  `/api/runs/${RUN_IDS.tuning}`,
                ].includes(call.path) &&
                call.status === 200,
            )
            if (!reportRead)
              failures.push(
                `opening saved tuning model did not read report via GET /api/report/${IDS.tuning} or /api/runs/<run_id>`,
              )
            const badReport = forbiddenMessage(reportCalls, 'open tuning report')
            if (badReport) failures.push(badReport)
            const reportState = await page.snapshot()
            if (!reportReady || !reportState.mainContent.includes(MARKERS.tuningPreview))
              failures.push(
                `tuning saved report did not render marker "${MARKERS.tuningPreview}" (hash="${reportState.hash}")`,
              )
            if (!reportState.mainText.includes(MARKERS.tuningPreview))
              failures.push('tuning report marker is not visible in the report view')

            // «К экспериментам» must return to the original saved-models list with tuning source.
            const back = await page.clickByText('^К экспериментам$', 'i')
            if (!back.ok) failures.push('report page has no "К экспериментам" link')
            else {
              const returnedReady = await page.waitFor(
                (target) => {
                  const norm = (s) => (s || '').replace(/\s+/g, ' ').trim()
                  const main = document.querySelector('main')
                  const root = document.querySelector('.saved-models')
                  const label = [...document.querySelectorAll('main label')].find((item) =>
                    /^Источник$/i.test(norm(item.innerText)),
                  )
                  const select = label ? document.getElementById(label.htmlFor) : null
                  return Boolean(
                    location.hash.includes('models') &&
                      root &&
                      main &&
                      select &&
                      !/Загружаем журнал/i.test(main.innerText || '') &&
                      (main.innerText || '').includes(target),
                  )
                },
                tuningTarget,
              )
              ui = await journalUi()
              if (!returnedReady)
                failures.push(
                  `"К экспериментам" did not return to a loaded models list with tuning model (hash="${ui.hash}", view=${ui.view}, source=${ui.source}, loading=${ui.loading})`,
                )
              if (ui.view !== 'saved' || !/Мои модели/i.test(ui.mode))
                failures.push(
                  `"К экспериментам" left the saved models list: hash="${ui.hash}", view=${ui.view}, mode="${ui.mode}"`,
                )
              if (ui.source !== 'tuning' || !/Подбор/i.test(ui.sourceText))
                failures.push(
                  `"К экспериментам" lost selected tuning source (hash="${ui.hash}", value=${ui.source}, text="${ui.sourceText}")`,
                )
              const returnedCards = ui.visibleCards.join(' ')
              if (ui.visibleCards.length !== 1 || !returnedCards.includes(tuningTarget))
                failures.push(
                  `"К экспериментам" did not restore tuning-filtered saved list (cards=${ui.visibleCards.length}, text="${returnedCards.slice(0, 180)}")`,
                )
              const returnLeaks = otherTargets.filter((target) => returnedCards.includes(target))
              if (returnLeaks.length)
                failures.push(
                  `"К экспериментам" restored unfiltered saved models: ${returnLeaks.join(', ')}`,
                )
              checkNoForeignSources(ui, 'return from report')
              const badBack = forbiddenMessage(api.since(mark), 'return from tuning report')
              if (badBack) failures.push(badBack)
            }
          }
        }
      }
      expectAll(failures.map((message) => ({ ok: false, message })), 'journal job -> saved')
      return `job→saved all models→tuning→report→back saved/tuning; calls: ${describeCalls(api.since(mark)) || 'GET only'}`
    })
  })

  // --- Narrow viewport 390x844 ---
  if (!opts.skipMobile) {
    await test('responsive:390x844', 'Narrow 390x844 viewport: key screens load with zero background work and no page-wide horizontal overflow', async () => {
      return createScenario(
        cdp,
        baseUrl,
        { width: 390, height: 844, mobile: true, deviceScaleFactor: 2 },
        async (page) => {
          const routes = [
            { hash: '#lab', marker: null },
            { hash: '#models?view=saved', marker: SAVED[0].config.target },
            { hash: '#practice/iris', marker: 'species_iris' },
            { hash: '#lab/tree?dataset=iris', marker: 'Дерево решений' },
            { hash: `#practice/saved/${IDS.comparison}`, marker: MARKERS.comparisonImportance },
          ]
          const failures = []
          for (const route of routes) {
            const mark = api.mark()
            await page.goto(route.hash)
            const state = await page.snapshot()
            const calls = api.since(mark)
            const bad = forbiddenMessage(calls, `mobile ${route.hash}`)
            if (bad) failures.push(bad)
            if (state.innerWidth !== 390)
              failures.push(`mobile ${route.hash}: viewport width ${state.innerWidth}, expected 390`)
            if (state.overflow > 1)
              failures.push(`mobile ${route.hash}: page overflows horizontally by ${state.overflow}px`)
            if (route.marker) {
              const ok =
                route.marker === 'Дерево решений'
                  ? state.mainText.includes(route.marker)
                  : stateHas(state, route.marker)
              if (!ok) failures.push(`mobile ${route.hash}: missing content marker "${route.marker}"`)
            }
            if (!state.mainText.trim()) failures.push(`mobile ${route.hash}: empty main content`)
          }
          expectAll(failures.map((message) => ({ ok: false, message })), '390x844')
          return `${routes.length} screens at 390x844`
        },
      )
    })
  }

  // --- Width matrix: catalog, journal, profile at 320/390/1000/1366 ---
  {
    const widths = [
      { width: 320, height: 640, mobile: true },
      { width: 390, height: 844, mobile: true },
      { width: 1000, height: 800, mobile: false },
      { width: 1366, height: 900, mobile: false },
    ].filter((entry) => !opts.skipMobile || !entry.mobile)
    await test(
      'responsive:width-matrix',
      'Catalog, journal and profile at 320/390/1000/1366: no overflow, clipped actions or background work',
      async () => {
        const failures = []
        for (const viewport of widths) {
          await createScenario(
            cdp,
            baseUrl,
            { ...viewport, deviceScaleFactor: 1 },
            async (page) => {
              const screens = [
                { hash: '#lab', marker: 'Дерево решений', kind: 'text' },
                { hash: '#models', marker: SAVED[0].config.target, kind: 'journal' },
                {
                  hash: '#datasets/iris',
                  marker: 'Распределение значений',
                  kind: 'profile',
                  openTab: 'Столбцы и распределения',
                },
              ]
              for (const screen of screens) {
                const mark = api.mark()
                await page.goto(screen.hash)
                if (screen.openTab) {
                  const tab = await page.clickByText(screen.openTab, 'i')
                  if (!tab.ok) {
                    failures.push(
                      `${viewport.width}px ${screen.hash}: no tab "${screen.openTab}" (buttons: ${(await page.snapshot()).clickables
                        .filter((t) => /обзор|столбц|распредел/i.test(t))
                        .join(' | ')})`,
                    )
                    continue
                  }
                  await page.waitForQuiet()
                  await sleep(120)
                }
                const state = await page.snapshot()
                const calls = api.since(mark)
                const tag = `${viewport.width}px ${screen.hash}`
                const bad = forbiddenMessage(calls, tag)
                if (bad) failures.push(bad)
                if (state.innerWidth !== viewport.width)
                  failures.push(`${tag}: viewport width ${state.innerWidth}, expected ${viewport.width}`)
                if (state.overflow > 1)
                  failures.push(`${tag}: page overflows horizontally by ${state.overflow}px`)
                if (state.clipped.length)
                  failures.push(`${tag}: clipped actions: ${state.clipped.join(' | ')}`)
                if (!state.mainText.trim()) failures.push(`${tag}: empty main content`)
                if (screen.kind === 'journal') {
                  const missing = missingTargets(state)
                  if (missing.length)
                    failures.push(`${tag}: journal misses saved models ${missing.join(', ')}`)
                } else if (
                  screen.kind === 'profile' ? !stateHas(state, screen.marker) : !state.mainText.includes(screen.marker)
                ) {
                  failures.push(`${tag}: missing content marker "${screen.marker}"`)
                }
                const profileCalls = calls.filter((c) => c.method === 'POST' && c.path === '/api/profile')
                if (screen.kind === 'profile' && !profileCalls.length)
                  failures.push(`${tag}: profile statistics were not requested`)
              }
            },
          )
        }
        expectAll(failures.map((message) => ({ ok: false, message })), 'width matrix')
        return `${widths.length} widths × 3 screens`
      },
    )
  }

  const failed = results.filter((r) => !r.ok)
  const passed = results.length - failed.length
  console.log('')
  console.log(`Summary: ${passed}/${results.length} checks passed, ${failed.length} failed`)
  if (failed.length) console.log(`Failed: ${failed.map((r) => r.id).join(', ')}`)
  exitCode = failed.length ? 1 : 0

  if (opts.jsonOut) {
    let head = null
    let frontendChanged = null
    try {
      head = spawnSync('git', ['rev-parse', '--short', 'HEAD'], { cwd: ROOT, encoding: 'utf8' }).stdout.trim()
      frontendChanged = spawnSync('git', ['status', '--short', '--', 'frontend/src'], { cwd: ROOT, encoding: 'utf8' })
        .stdout.trim()
        .split(/\r?\n/)
        .filter(Boolean)
    } catch {
      /* best effort metadata */
    }
    const report = {
      startedAt,
      finishedAt: new Date().toISOString(),
      gitHead: head || null,
      frontendChanges: frontendChanged || [],
      browser: chromeHandle?.browser || null,
      viteUrl: baseUrl,
      fixtureApiPort: apiHandle?.port || null,
      fixtures: { datasets: DATASETS.map((d) => ({ id: d.id, name: d.name })), saved: SAVED.map((m) => ({ id: m.id, target: m.config.target, algorithm: m.config.algorithm })) },
      results,
      passed,
      failed: failed.length,
      exitCode,
    }
    fs.writeFileSync(opts.jsonOut, JSON.stringify(report, null, 2) + '\n', 'utf8')
    console.log(`JSON report: ${opts.jsonOut}`)
  }
} catch (error) {
  console.error(`Fatal setup error: ${error instanceof Error ? error.stack || error.message : String(error)}`)
  exitCode = 2
} finally {
  try {
    if (cdp) await cdp.send('Browser.close')
  } catch {
    /* ignore */
  }
  try {
    cdp?.ws?.close()
  } catch {
    /* ignore */
  }
  if (chromeHandle) await chromeHandle.close()
  if (viteHandle) await viteHandle.close()
  if (apiHandle) await apiHandle.close()
}

process.exit(exitCode)
