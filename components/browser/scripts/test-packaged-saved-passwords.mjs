/* global clearTimeout, console, process, setTimeout */
import { spawn, spawnSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { existsSync, mkdirSync, realpathSync, rmSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { URL } from 'node:url';
import {
  readSavedPasswordsProfile,
  savedPasswordsModule,
  savedPasswordsProfilePath,
} from './saved-passwords-provisioning.mjs';

const marker = 'ORYN_SAVED_PASSWORDS_SMOKE_RESULT ';
const releaseId = 'ai.ocno.oryn.browser';
const developmentId = `${releaseId}.localdevelopment`;
const usage =
  'Usage: node scripts/test-packaged-saved-passwords.mjs <path to Oryn Browser.app> [--expect-unavailable]';

function capture(command, arguments_) {
  const result = spawnSync(command, arguments_, { encoding: 'utf8' });
  if (result.error || result.status !== 0) {
    throw new Error(`${command} failed during Saved passwords verification.`);
  }
  return result.stdout.trim();
}

async function main(args) {
  const [appValue, option] = args;
  if (
    !appValue ||
    appValue.startsWith('--') ||
    args.length > 2 ||
    (option && option !== '--expect-unavailable')
  ) {
    throw new Error(usage);
  }
  if (process.platform !== 'darwin' || process.arch !== 'arm64') {
    throw new Error('Saved passwords verification requires Apple Silicon macOS.');
  }
  const app = realpathSync(resolve(appValue));
  const expectUnavailable = option === '--expect-unavailable';
  const profile = savedPasswordsProfilePath(app);
  if (!expectUnavailable && !existsSync(profile)) {
    throw new Error(
      'This app has no embedded Saved passwords provisioning profile. Real Keychain storage cannot be tested.',
    );
  }
  if (expectUnavailable && existsSync(profile)) {
    throw new Error(
      'The unavailability test requires an app without an embedded provisioning profile.',
    );
  }
  if (!existsSync(join(app, savedPasswordsModule))) {
    throw new Error('This app is missing the native Saved passwords module.');
  }
  const plist = join(app, 'Contents', 'Info.plist');
  const plistValue = (key) =>
    capture('/usr/bin/plutil', ['-extract', key, 'raw', '-o', '-', plist]);
  const identifier = plistValue('CFBundleIdentifier');
  const executableName = plistValue('CFBundleExecutable');
  const release = identifier === releaseId && executableName === 'Oryn Browser';
  const local = identifier === developmentId && executableName === 'Oryn Browser Local';
  if (!release && !(expectUnavailable && local))
    throw new Error('Unexpected Oryn application identity.');
  if (expectUnavailable) {
    capture('/usr/bin/codesign', ['--verify', '--strict', app]);
  } else {
    const team = readSavedPasswordsProfile(profile, process.env.ORYN_APPLE_TEAM_ID);
    const requirement = `anchor apple generic and identifier "${releaseId}" and certificate leaf[field.1.2.840.113635.100.6.1.13] exists and certificate leaf[subject.OU] = "${team}"`;
    capture('/usr/bin/codesign', ['--verify', '--strict', '-R', `=${requirement}`, app]);
  }
  assertEmbeddedHarness(app);

  const runId = randomUUID();
  const profilePath = join(realpathSync(tmpdir()), `oryn-saved-passwords-smoke-${runId}`);
  mkdirSync(profilePath, { mode: 0o700 });
  const executable = join(app, 'Contents', 'MacOS', executableName);
  const run = (phase) => runPhase(executable, profilePath, runId, phase);
  let canRemoveProfile = expectUnavailable;
  try {
    if (expectUnavailable) {
      assertResult(await run('unavailable'), { vaultUnavailable: true, saveRejected: true });
      console.log(
        'Saved passwords unavailable as expected. Real Keychain storage was not verified.',
      );
      return;
    }
    try {
      assertResult(await run('seed'), { stored: true });
      console.log('Saved the synthetic login in macOS Keychain.');
      console.error('Approve the macOS prompt to verify and replace the synthetic password.');
      assertResult(await run('replace'), {
        authenticatedOriginalAfterRestart: true,
        replaced: true,
      });
      console.error('Approve the macOS prompt to verify the replacement after restarting.');
      assertResult(await run('verify'), { authenticatedReplacementAfterRestart: true });
    } finally {
      try {
        assertResult(await run('cleanup'), { clean: true });
        canRemoveProfile = true;
      } catch (error) {
        console.error(error.message);
      }
    }
    if (!canRemoveProfile) throw new Error('Saved passwords test cleanup did not complete.');
    console.log(
      'Saved passwords passed real macOS Keychain storage, restart, authentication, replacement, and deletion.',
    );
  } finally {
    if (canRemoveProfile) rmSync(profilePath, { recursive: true, force: true });
    else
      console.error(
        `Synthetic test cleanup failed. The isolated test profile is retained at ${profilePath}`,
      );
  }
}

function assertEmbeddedHarness(app) {
  const appRequire = createRequire(new URL('../apps/browser/package.json', import.meta.url));
  const builderRequire = createRequire(appRequire.resolve('electron-builder'));
  const packagerRequire = createRequire(builderRequire.resolve('app-builder-lib'));
  const { extractFile } = packagerRequire('@electron/asar');
  const archive = join(app, 'Contents', 'Resources', 'app.asar');
  const manifest = JSON.parse(extractFile(archive, 'package.json').toString('utf8'));
  if (manifest.orynBuildFlavor !== undefined && manifest.orynBuildFlavor !== 'local-development') {
    throw new Error('This app has a build flavor that Oryn rejects at startup.');
  }
  const code = extractFile(archive, manifest.main.replace(/^\.\//u, ''));
  if (!code.includes(marker))
    throw new Error('This signed app predates the Saved passwords test harness.');
}

function assertResult(receipt, expected) {
  if (Object.entries(expected).some(([field, value]) => receipt[field] !== value)) {
    throw new Error(`Saved passwords test phase ${receipt.phase} reported an incomplete result.`);
  }
}

function runPhase(executable, profilePath, runId, phase) {
  return new Promise((resolvePhase, rejectPhase) => {
    const env = {
      ...process.env,
      ORYN_PROFILE_ROOT: profilePath,
      ORYN_SAVED_PASSWORDS_SMOKE: phase,
      ORYN_SAVED_PASSWORDS_SMOKE_ID: runId,
    };
    delete env.ELECTRON_RUN_AS_NODE;
    delete env.LOCAL_AI_SMOKE_TEST;
    delete env.NODE_OPTIONS;
    const child = spawn(executable, { env, stdio: ['ignore', 'pipe', 'inherit'] });
    let output = '';
    child.stdout.setEncoding('utf8');
    child.stdout.on('data', (data) => {
      if (output.length + data.length > 64 * 1024) child.kill('SIGKILL');
      else output += data;
    });
    const timer = setTimeout(() => child.kill('SIGKILL'), 180_000);
    child.once('error', (error) => {
      clearTimeout(timer);
      rejectPhase(error);
    });
    child.once('close', (code) => {
      clearTimeout(timer);
      try {
        const lines = output.split('\n').filter((line) => line.startsWith(marker));
        if (code !== 0 || lines.length !== 1) throw new Error();
        const result = JSON.parse(lines[0].slice(marker.length));
        if (result.phase !== phase) throw new Error();
        resolvePhase(result);
      } catch {
        rejectPhase(
          new Error(`Saved passwords test phase ${phase} did not complete successfully.`),
        );
      }
    });
  });
}

main(process.argv.slice(2)).catch((error) => {
  console.error(error.message);
  process.exitCode = 1;
});
