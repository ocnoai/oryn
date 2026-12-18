/* global module, require */
/* eslint-disable @typescript-eslint/no-require-imports -- Loaded by the source-only test harness. */
const { existsSync, readFileSync, writeFileSync } = require('node:fs');
const { join } = require('node:path');

// Only account metadata is persisted. Each write must match the synthetic fixture password.
module.exports = function createPublisherTestKeychain(profile, fixtureOrigin, fixturePassword) {
  const file = join(profile, 'publisher-test-accounts.json');
  const list = () => (existsSync(file) ? JSON.parse(readFileSync(file, 'utf8')) : []);
  const has = (origin, username) =>
    list().some((account) => account.origin === origin && account.username === username);
  const write = (accounts) => writeFileSync(file, JSON.stringify(accounts), { mode: 0o600 });
  const check = (origin, password) => {
    if (origin !== fixtureOrigin || password !== fixturePassword)
      throw new Error('Expected the synthetic Publisher login');
  };
  const keychainError = (code) => Object.assign(new Error(code), { code });
  return {
    list,
    add(_scope, origin, username, password) {
      check(origin, password);
      if (has(origin, username)) throw keychainError('SAVED_PASSWORD_EXISTS');
      write([...list(), { origin, username }]);
    },
    replace(_scope, origin, username, password) {
      check(origin, password);
      if (!has(origin, username)) throw keychainError('SAVED_PASSWORD_NOT_FOUND');
    },
    remove(_scope, origin, username) {
      write(list().filter((account) => account.origin !== origin || account.username !== username));
    },
    get(_scope, origin, username) {
      if (!has(origin, username)) throw keychainError('SAVED_PASSWORD_NOT_FOUND');
      return fixturePassword;
    },
    cancelGet() {},
  };
};
