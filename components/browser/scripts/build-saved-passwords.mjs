import { spawnSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath, URL } from 'node:url';
import process from 'node:process';

if (process.platform !== 'darwin') process.exit(0);

const appRoot = fileURLToPath(new URL('../apps/browser/', import.meta.url));
const require = createRequire(join(appRoot, 'package.json'));
const include = join(dirname(require.resolve('node-api-headers/package.json')), 'include');
const helperRoot = join(appRoot, 'build/helpers');
const result = spawnSync(
  '/usr/bin/clang++',
  [
    '-bundle',
    '-fobjc-arc',
    '-std=c++17',
    '-mmacosx-version-min=14.0',
    '-undefined',
    'dynamic_lookup',
    '-I',
    include,
    '-framework',
    'Foundation',
    '-framework',
    'LocalAuthentication',
    '-framework',
    'Security',
    '-o',
    join(helperRoot, 'saved_passwords.node'),
    join(helperRoot, 'saved_passwords.mm'),
  ],
  { stdio: 'inherit' },
);
if (result.error) throw result.error;
if (result.status !== 0) process.exit(result.status ?? 1);
