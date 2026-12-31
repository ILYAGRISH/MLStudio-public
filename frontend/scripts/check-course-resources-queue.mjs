import assert from 'node:assert/strict'
import { createQueueController, buildQueueSeeds } from '../src/courseResourceQueue.ts'

const seed = (id, action = `asset:${id}`) => ({
  id, lectureIndex: 7, lecture: 'L08', name: id, title: `Файл ${id}`,
  action, sourceId: 'default', sourceLabel: 'Первоисточник · edunet.kea.su', sizeBytes: 10,
})

async function main() {
  // buildQueueSeeds deduplicates and preserves the explicitly selected source action.
  const seeds = buildQueueSeeds([
    { id: 'a', lectureIndex: 4, lecture: 'L05', name: 'a', title: 'A', source: { id: 'github', action: 'github:a', label: 'GitHub', sizeBytes: 100 } },
    { id: 'a', lectureIndex: 4, lecture: 'L05', name: 'a', title: 'A', source: { id: 'original', action: 'asset:a', label: 'Original', sizeBytes: null } },
    { id: 'b', lectureIndex: 7, lecture: 'L08', name: 'b', title: 'B', source: { id: 'default', action: 'asset:b', label: 'Original', sizeBytes: 5 } },
  ])
  assert.equal(seeds.length, 2)
  assert.equal(seeds[0].action, 'github:a')
  assert.equal(seeds[0].sourceLabel, 'GitHub')
  assert.deepEqual(seeds.map((x) => x.id), ['a', 'b'])

  // Sequential success, one job at a time, idempotent completion and no automatic retry.
  {
    let activeJobs = 0; let maxActive = 0; const posts = []; const jobs = new Map()
    const transport = {
      async getSetup(index) { return { job: jobs.get(index) ?? null } },
      async startSetup(index, action) {
        posts.push(action); activeJobs += 1; maxActive = Math.max(maxActive, activeJobs)
        const job = { id: `job-${posts.length}`, index, action, state: 'running', message: 'Идёт подготовка…' }
        jobs.set(index, job)
        setTimeout(() => { activeJobs -= 1; job.state = 'done'; job.message = 'Файл подготовлен.' }, 4)
        return { status: 200, job: { ...job } }
      },
      async sleep(ms) { await new Promise((r) => setTimeout(r, 1)) },
    }
    const q = createQueueController(transport)
    assert.equal(q.start([seed('a'), seed('b')]), true)
    await q.waitForIdle()
    assert.deepEqual(posts, ['asset:a', 'asset:b'])
    assert.equal(maxActive, 1)
    const snap = q.getSnapshot()
    assert.equal(snap.active, false)
    assert.equal(snap.done, 2); assert.equal(snap.failed, 0); assert.equal(snap.skipped, 0)
    assert.equal(snap.entries.every((e) => e.status === 'done'), true)
    assert.equal(q.retryFailed(), false)
    // A new start while active is refused.
    assert.equal(q.start([seed('c')]), true)
    assert.equal(q.start([seed('d')]), false)
    await q.waitForIdle()
  }

  // Partial failure: queue continues, reports the exact error, retries only failed items.
  {
    let failFirst = true; const posts = []
    const jobs = new Map()
    const transport = {
      async getSetup(index) { return { job: jobs.get(index) ?? null } },
      async startSetup(index, action) {
        posts.push(action)
        const fail = failFirst && action === 'github:a'
        if (action === 'github:a') failFirst = false
        const job = { id: `job-${posts.length}`, index, action, state: 'running', message: '' }
        jobs.set(index, job)
        setTimeout(() => {
          job.state = fail ? 'error' : 'done'
          job.message = fail ? 'Источник недоступен; повтор не меняет источник.' : 'Готово.'
        }, 2)
        return { status: 200, job: { ...job } }
      },
      async sleep() { await new Promise((r) => setTimeout(r, 1)) },
    }
    const q = createQueueController(transport)
    q.start([seed('a', 'github:a'), seed('b', 'asset:b')])
    await q.waitForIdle()
    let snap = q.getSnapshot()
    assert.deepEqual(posts, ['github:a', 'asset:b'])
    assert.equal(snap.done, 1); assert.equal(snap.failed, 1)
    assert.match(snap.entries[0].message, /не меняет источник/)
    assert.equal(q.retryFailed(), true)
    await q.waitForIdle()
    snap = q.getSnapshot()
    assert.deepEqual(posts, ['github:a', 'asset:b', 'github:a'])
    assert.equal(snap.done, 2); assert.equal(snap.failed, 0)
    assert.equal(q.retryFailed(), false)
  }

  // Stop after current file: finish running job, skip all remaining without POSTs.
  {
    const posts = []; let release
    const jobs = new Map()
    const transport = {
      async getSetup(index) { return { job: jobs.get(index) ?? null } },
      async startSetup(index, action) {
        posts.push(action)
        const job = { id: `job-${posts.length}`, index, action, state: 'running', message: 'Идёт…' }
        jobs.set(index, job)
        release = () => { job.state = 'done'; job.message = 'Готово.' }
        return { status: 200, job: { ...job } }
      },
      async sleep(ms) { await new Promise((r) => setTimeout(r, 1)) },
    }
    const q = createQueueController(transport)
    q.start([seed('a'), seed('b'), seed('c')])
    await new Promise((r) => setTimeout(r, 3))
    q.stopAfterCurrent()
    assert.equal(q.getSnapshot().stopping, true)
    release()
    await q.waitForIdle()
    const snap = q.getSnapshot()
    assert.deepEqual(posts, ['asset:a'])
    assert.equal(snap.entries[0].status, 'done')
    assert.equal(snap.entries[1].status, 'skipped')
    assert.equal(snap.entries[2].status, 'skipped')
    assert.equal(snap.active, false)
  }

  // Existing protection: queue waits for another running job / 409 and never starts in parallel.
  {
    const posts = []; let external = true; let externalPolls = 0; let rejectOnce = true
    const jobs = new Map()
    const transport = {
      async getSetup(index) {
        if (external) { externalPolls += 1; return { job: { id: 'other', state: externalPolls < 2 ? 'running' : 'done' } } }
        return { job: jobs.get(index) ?? null }
      },
      async startSetup(index, action) {
        if (rejectOnce) { rejectOnce = false; external = false; return { status: 409 } }
        posts.push(action)
        const job = { id: `own-${posts.length}`, index, action, state: 'running', message: '' }
        jobs.set(index, job)
        setTimeout(() => { job.state = 'done'; job.message = 'Ок.' }, 2)
        return { status: 200, job: { ...job } }
      },
      async sleep() { await new Promise((r) => setTimeout(r, 1)) },
    }
    const q = createQueueController(transport)
    q.start([seed('a')])
    await q.waitForIdle()
    const snap = q.getSnapshot()
    assert.deepEqual(posts, ['asset:a'])
    assert.equal(snap.done, 1)
    assert.ok(externalPolls >= 2, 'must wait while another job is running')
    assert.equal(snap.entries[0].status, 'done')
  }

  // Changing state during polling is not reported as success and does not silently re-send POST.
  {
    let posts = 0
    const transport = {
      async getSetup() { return { job: posts === 0 ? null : { id: 'replaced', state: 'running', message: '' } } },
      async startSetup() {
        posts += 1
        return { status: 200, job: { id: 'ours', state: 'running', message: '' } }
      },
      async sleep() { await new Promise((r) => setTimeout(r, 1)) },
    }
    const q = createQueueController(transport)
    q.start([seed('a')])
    await q.waitForIdle()
    const snap = q.getSnapshot()
    assert.equal(posts, 1)
    assert.equal(snap.entries[0].status, 'error')
    assert.equal(snap.done, 0)
  }

  console.log('OK: course resources queue checks passed')
}

main().catch((error) => { console.error(error); process.exit(1) })
