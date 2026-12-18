import { spawnSync } from 'node:child_process';
import { chmodSync, copyFileSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const appId = 'ai.ocno.oryn.browser';
const appIdentifier = 'com.apple.application-identifier';
const teamIdentifier = 'com.apple.developer.team-identifier';
const teamPattern = /^[A-Z0-9]{10}$/u;
export const savedPasswordsModule = 'Contents/Resources/helpers/saved_passwords.node';

export function savedPasswordsEntitlements(team) {
  if (!teamPattern.test(team)) throw new Error('Invalid Saved Passwords Apple team identifier.');
  return {
    [appIdentifier]: `${team}.${appId}`,
    [teamIdentifier]: team,
  };
}

function run(command, args, input) {
  const result = spawnSync(command, args, { input, maxBuffer: 8 * 1024 * 1024 });
  if (result.error || result.status !== 0)
    throw new Error('Cannot read or prepare the Saved Passwords provisioning profile.');
  return result.stdout;
}

function profileValue(plist, key, format) {
  return run('/usr/bin/plutil', ['-extract', key, format, '-o', '-', '-'], plist).toString().trim();
}

export function readSavedPasswordsProfile(path, expectedTeamId) {
  const plist = run('/usr/bin/security', ['cms', '-D', '-i', path]);
  const [team, ...extraTeams] = JSON.parse(profileValue(plist, 'TeamIdentifier', 'json'));
  const platforms = JSON.parse(profileValue(plist, 'Platform', 'json'));
  const entitlements = JSON.parse(profileValue(plist, 'Entitlements', 'json'));
  const expiry = Date.parse(profileValue(plist, 'ExpirationDate', 'raw'));
  const authorised = savedPasswordsEntitlements(team);
  if (
    extraTeams.length ||
    (expectedTeamId && team !== expectedTeamId) ||
    !platforms.includes('OSX') ||
    profileValue(plist, 'ProvisionsAllDevices', 'raw') !== 'true' ||
    !Number.isFinite(expiry) ||
    expiry <= Date.now() ||
    Object.entries(authorised).some(([key, value]) => entitlements[key] !== value)
  ) {
    throw new Error(
      'Saved Passwords requires an unexpired Developer ID provisioning profile for Oryn Browser and its signing team.',
    );
  }
  return team;
}

export function savedPasswordsProfilePath(app) {
  return join(app, 'Contents', 'embedded.provisionprofile');
}

export function prepareSavedPasswordsSigning({
  app,
  profilePath,
  expectedTeamId,
  baseEntitlements,
}) {
  if (!teamPattern.test(expectedTeamId)) {
    throw new Error('Saved Passwords provisioning requires ORYN_APPLE_TEAM_ID.');
  }
  const staging = mkdtempSync(join(tmpdir(), 'oryn-saved-passwords-signing-'));
  const cleanUp = () => rmSync(staging, { recursive: true, force: true });
  try {
    const stagedProfile = join(staging, 'saved-passwords.provisionprofile');
    copyFileSync(profilePath, stagedProfile);
    const team = readSavedPasswordsProfile(stagedProfile, expectedTeamId);
    const entitlements = join(staging, 'main-entitlements.plist');
    const base = JSON.parse(
      run('/usr/bin/plutil', ['-convert', 'json', '-o', '-', baseEntitlements]),
    );
    run(
      '/usr/bin/plutil',
      ['-convert', 'xml1', '-o', entitlements, '-'],
      JSON.stringify({ ...base, ...savedPasswordsEntitlements(team) }),
    );
    const embeddedProfile = savedPasswordsProfilePath(app);
    copyFileSync(stagedProfile, embeddedProfile);
    chmodSync(embeddedProfile, 0o644);
    return { entitlements, cleanUp };
  } catch (error) {
    cleanUp();
    throw error;
  }
}
