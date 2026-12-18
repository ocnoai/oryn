import assert from 'node:assert/strict';
import { Buffer } from 'node:buffer';
import { createHash } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { PassThrough } from 'node:stream';
import { setImmediate } from 'node:timers/promises';
import { test } from 'node:test';
import { URL } from 'node:url';

const appRequire = createRequire(new URL('../apps/browser/package.json', import.meta.url));
const updaterRequire = createRequire(appRequire.resolve('electron-updater'));
const { ElectronHttpExecutor } = updaterRequire('./electronHttpExecutor.js');
const { CancellationToken } = updaterRequire('builder-util-runtime');
const url = new URL('https://updates.example.test/Oryn-Browser-0.1.7-arm64.zip');
const bytes = Buffer.from('signed update fixture');
const options = () => ({
  cancellationToken: new CancellationToken(),
  sha512: createHash('sha512').update(bytes).digest('base64'),
});

async function temporaryDestination(t) {
  const root = await mkdtemp(join(tmpdir(), 'oryn-updater-download-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  return join(root, 'update.zip');
}

function executorWithResponse(complete, closeAllConnections = async () => {}) {
  const executor = new ElectronHttpExecutor(null);
  const request = new EventEmitter();
  const response = new PassThrough();
  response.statusCode = 200;
  response.headers = { 'content-length': String(bytes.length) };
  let responseArrived;
  const responseStarted = new Promise((resolve) => {
    responseArrived = resolve;
  });
  request.abort = () => response.destroy();
  executor.cachedSession = { closeAllConnections };
  executor.createRequest = (_requestOptions, callback) => {
    request.end = () => {
      // Electron closes the writable request body before the network response arrives.
      request.emit('close');
      void setImmediate().then(() => {
        callback(response);
        responseArrived();
        if (complete) response.end(bytes);
        else response.write(bytes.subarray(0, 1));
      });
    };
    return request;
  };
  return { executor, response, responseStarted };
}

test('downloads and verifies ZIP bytes after the writable request body closes', async (t) => {
  const destination = await temporaryDestination(t);
  const { executor } = executorWithResponse(true);
  assert.equal(await executor.download(url, destination, options()), destination);
  assert.deepEqual(await readFile(destination), bytes);
});

test(
  'cancel destroys the stalled response and waits for the updater session to drain',
  { timeout: 5000 },
  async (t) => {
    const destination = await temporaryDestination(t);
    let releaseDrain;
    const draining = new Promise((resolve) => {
      releaseDrain = resolve;
    });
    let drainCalls = 0;
    const { executor, response, responseStarted } = executorWithResponse(false, () => {
      drainCalls++;
      return draining;
    });
    const downloadOptions = options();
    const download = executor.download(url, destination, downloadOptions);
    let settled = false;
    const checked = assert.rejects(download, /cancelled/).then(() => {
      settled = true;
    });
    try {
      await responseStarted;
      downloadOptions.cancellationToken.cancel();
      await setImmediate();
      assert.equal(response.destroyed, true);
      assert.equal(settled, false);
    } finally {
      releaseDrain();
    }
    await checked;
    assert.equal(drainCalls, 1);
  },
);
