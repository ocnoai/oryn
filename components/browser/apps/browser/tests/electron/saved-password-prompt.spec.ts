import {
  _electron as electron,
  expect,
  test,
  type ElectronApplication,
  type Page,
} from '@playwright/test';
import { execFileSync } from 'node:child_process';
import { X509Certificate } from 'node:crypto';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { createServer, type Server } from 'node:https';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const username = 'publisher-login-test';
const password = 'a synthetic passphrase for this test';
const loginPath = '/api/auth/login';
const sessionCookie = 'fixture-session=signed-in';

// Keep the fixture's submit, cookie and same-origin replacement navigation aligned
// with Publisher. Its synthetic account only exists for this test.
function publisherFixture(request: IncomingMessage, response: ServerResponse): void {
  const signedIn = request.headers.cookie?.split('; ').includes(sessionCookie) ?? false;
  response.setHeader('Cache-Control', 'no-store');
  if (request.url === loginPath && request.method === 'POST') {
    let data = '';
    request.setEncoding('utf8');
    request.on('data', (chunk: string) => {
      data += chunk;
    });
    request.on('end', () => {
      let accepted = false;
      try {
        const values = JSON.parse(data);
        accepted =
          values.username.trim().toLowerCase() === username && values.password === password;
      } catch {
        // A malformed fixture sign-in fails the same way as an incorrect password.
      }
      response.setHeader('Content-Type', 'application/json');
      if (accepted)
        response.setHeader(
          'Set-Cookie',
          `${sessionCookie}; Path=/; Secure; HttpOnly; SameSite=Strict`,
        );
      response.writeHead(accepted ? 200 : 401);
      response.end(JSON.stringify({ authenticated: accepted }));
    });
    return;
  }
  if (request.url === '/api/auth/status') {
    response.setHeader('Content-Type', 'application/json');
    response.end(JSON.stringify({ authenticated: signedIn, user: signedIn ? { username } : null }));
    return;
  }
  if (request.url === '/api/auth/logout' && request.method === 'POST') {
    response.setHeader(
      'Set-Cookie',
      'fixture-session=; Max-Age=0; Path=/; Secure; HttpOnly; SameSite=Strict',
    );
    response.writeHead(204).end();
    return;
  }
  if (request.url !== '/') {
    response.writeHead(404).end();
    return;
  }
  response.setHeader('Content-Type', 'text/html; charset=utf-8');
  response.end(
    signedIn
      ? `<!doctype html><title>Publisher fixture</title><h1>Publisher workspace</h1>
         <button id="sign-out">Sign out</button><script>
         document.getElementById('sign-out').onclick = async () => {
           await fetch('/api/auth/logout', { method: 'POST' });
           location.replace('/');
         };
         </script>`
      : `<!doctype html><title>Publisher fixture</title>
         <form id="auth-form" method="post" action="${loginPath}">
           <label for="auth-username">Username</label>
           <input id="auth-username" name="username" autocomplete="username" required>
           <label for="auth-password">Password</label>
           <input id="auth-password" name="password" type="password" autocomplete="current-password" required>
           <button type="submit">Sign in</button>
           <p role="alert"></p>
         </form>
         <script>
           const form = document.getElementById('auth-form');
           const account = document.getElementById('auth-username');
           const secret = document.getElementById('auth-password');
           form.onsubmit = async (event) => {
             event.preventDefault();
             const result = await fetch(form.action, {
               method: 'POST',
               credentials: 'same-origin',
               headers: { 'Content-Type': 'application/json' },
               body: JSON.stringify({ username: account.value, password: secret.value }),
             });
             if (result.ok) {
               form.remove();
               location.replace('/');
             } else {
               form.querySelector('[role=alert]').textContent = 'Incorrect username or password.';
             }
             secret.value = '';
           };
         </script>`,
  );
}

test('Publisher sign-in requires consent to save and the saved password fills after restart', async () => {
  test.skip(
    Boolean(process.env.ORYN_PACKAGED_APP),
    'This test uses the source-only mock Keychain.',
  );
  test.setTimeout(60_000);
  const directory = await mkdtemp(join(tmpdir(), 'oryn-publisher-save-password-'));
  const profile = join(directory, 'profile');
  const keyFile = join(directory, 'leaf.key');
  const certFile = join(directory, 'leaf.crt');
  let server: Server | undefined;
  let app: ElectronApplication | undefined;
  try {
    await mkdir(join(profile, 'browser-core'), { recursive: true });
    await writeFile(
      join(profile, 'browser-core/appearance.json'),
      JSON.stringify({ version: 1, theme: 'light', density: 'default', onboardingComplete: true }),
    );
    execFileSync(
      'openssl',
      [
        'req',
        '-x509',
        '-newkey',
        'rsa:2048',
        '-nodes',
        '-days',
        '1',
        '-subj',
        '/CN=127.0.0.1',
        '-addext',
        'subjectAltName=IP:127.0.0.1',
        '-keyout',
        keyFile,
        '-out',
        certFile,
      ],
      { stdio: 'ignore' },
    );
    const cert = await readFile(certFile);
    const fixture = createServer({ cert, key: await readFile(keyFile) }, publisherFixture);
    server = fixture;
    await new Promise<void>((ready, reject) => {
      fixture.once('error', reject).listen(0, '127.0.0.1', ready);
    });
    const address = fixture.address();
    if (!address || typeof address === 'string') throw new Error('Missing fixture address.');
    const origin = `https://127.0.0.1:${address.port}`;
    const fingerprint = new X509Certificate(cert).fingerprint256;

    const launch = async (): Promise<{ chrome: Page; page: Page }> => {
      app = await electron.launch({
        ...(process.env.ORYN_SOURCE_ELECTRON
          ? { executablePath: process.env.ORYN_SOURCE_ELECTRON }
          : {}),
        args: [
          resolve('.'),
          '--use-mock-keychain',
          '--no-proxy-server',
          '--disable-background-networking',
        ],
        env: {
          PATH: process.env.PATH ?? '/usr/bin:/bin',
          TMPDIR: process.env.TMPDIR ?? tmpdir(),
          LANG: 'en_US.UTF-8',
          ORYN_PROFILE_ROOT: profile,
          ORYN_ENGINE_DIR: join(profile, 'unavailable-engine'),
          ORYN_TEST_PUBLISHER_ORIGIN: origin,
          ORYN_TEST_PUBLISHER_PASSWORD: password,
        },
      });
      const context = app.context();
      const chromePage = () => context.pages().find((page) => /index\.html$/.test(page.url()));
      await expect.poll(chromePage).toBeTruthy();
      const chrome = chromePage()!;
      await app.evaluate(({ session }, expectedFingerprint) => {
        const { X509Certificate: Certificate } = process.getBuiltinModule('node:crypto') as {
          X509Certificate: typeof X509Certificate;
        };
        session.defaultSession.setCertificateVerifyProc((request, callback) => {
          try {
            const certificate = new Certificate(request.certificate.data);
            callback(
              request.hostname === '127.0.0.1' &&
                certificate.fingerprint256 === expectedFingerprint &&
                certificate.checkIP('127.0.0.1')
                ? 0
                : -2,
            );
          } catch {
            callback(-2);
          }
        });
        globalThis.fetch = async () => {
          throw new Error('OFFLINE_PUBLISHER_FIXTURE');
        };
      }, fingerprint);
      const addressField = chrome.getByRole('combobox', { name: 'Address and search' });
      const website = () => context.pages().find((page) => page.url() === `${origin}/`);
      await addressField.fill(origin);
      await addressField.press('Enter');
      await expect.poll(website).toBeTruthy();
      const page = website()!;
      await expect(page.getByRole('button', { name: 'Sign in', exact: true })).toBeVisible();
      await expect
        .poll(() =>
          chrome.evaluate(async () => (await window.browser.getBrowserData()).connection?.state),
        )
        .toBe('secure');
      return { chrome, page };
    };

    let { chrome, page } = await launch();
    const offer = chrome.getByRole('dialog', { name: 'Save password?', exact: true });
    const getVault = () => chrome.evaluate(() => window.browser.listSavedLogins());
    const signIn = async (secret: string, method: 'click' | 'enter') => {
      await page.getByLabel('Username', { exact: true }).fill(username.toUpperCase());
      const passwordField = page.getByLabel('Password', { exact: true });
      await passwordField.fill(secret);
      if (method === 'enter') await passwordField.press('Enter');
      else await page.getByRole('button', { name: 'Sign in', exact: true }).click();
    };
    const signOut = async () => {
      await page.getByRole('button', { name: 'Sign out', exact: true }).click();
      await expect(page.getByRole('button', { name: 'Sign in', exact: true })).toBeVisible();
    };

    await signIn('An incorrect synthetic password', 'click');
    await expect(page.getByRole('alert')).toHaveText('Incorrect username or password.');
    await expect(offer).toHaveCount(0);
    expect(await getVault()).toEqual({ available: true, logins: [] });

    await page.locator('#auth-form').evaluate(
      (form, values) => {
        form.querySelector<HTMLInputElement>('#auth-username')!.value = values.username;
        form.querySelector<HTMLInputElement>('#auth-password')!.value = values.password;
        (form as HTMLFormElement).requestSubmit();
      },
      { username, password },
    );
    await expect(page.getByRole('heading', { name: 'Publisher workspace' })).toBeVisible();
    await expect(offer).toHaveCount(0);
    expect(await getVault()).toEqual({ available: true, logins: [] });
    await signOut();

    await signIn(password, 'click');
    await expect(page.getByRole('heading', { name: 'Publisher workspace' })).toBeVisible();
    await expect(offer).toBeVisible();
    await expect(offer).toContainText(origin);
    await expect(offer).toContainText(username);
    await expect(offer).not.toContainText(password);
    expect(await getVault()).toEqual({ available: true, logins: [] });
    await offer.getByRole('button', { name: 'Not now', exact: true }).click();
    await expect(offer).toHaveCount(0);
    expect(await getVault()).toEqual({ available: true, logins: [] });

    await signOut();
    await signIn(password, 'enter');
    await expect(offer).toBeVisible();
    await offer.getByRole('button', { name: 'Save', exact: true }).click();
    await expect(offer).toHaveCount(0);
    await expect.poll(getVault).toEqual({
      available: true,
      logins: [{ id: expect.any(String), origin, username }],
    });

    await signOut();
    const addressField = chrome.getByRole('combobox', { name: 'Address and search' });
    await addressField.fill('about:blank');
    await addressField.press('Enter');
    await expect(page).toHaveURL('about:blank');
    await app!.close();
    app = undefined;
    ({ chrome, page } = await launch());
    expect(await getVault()).toEqual({
      available: true,
      logins: [{ id: expect.any(String), origin, username }],
    });
    await chrome.getByRole('button', { name: 'Fill password', exact: true }).click();
    await chrome
      .getByRole('dialog', { name: 'Fill password', exact: true })
      .getByRole('button', { name: username, exact: true })
      .click();
    await expect(page.getByLabel('Username', { exact: true })).toHaveValue(username);
    await expect(page.getByLabel('Password', { exact: true })).toHaveValue(password);
    await expect(page.getByRole('button', { name: 'Sign in', exact: true })).toBeVisible();
  } finally {
    try {
      await app?.close();
    } finally {
      server?.closeAllConnections();
      if (server?.listening) await new Promise<void>((closed) => server!.close(() => closed()));
      await rm(directory, { recursive: true, force: true });
    }
  }
});
