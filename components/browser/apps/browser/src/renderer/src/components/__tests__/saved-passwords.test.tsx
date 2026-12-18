// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type {
  SavedLogin,
  SavedLoginFillOptions,
  SavedLoginList,
} from '../../../../shared/saved-logins';
import { BrowserDialog } from '../BrowserDialog';
import { SavedPasswordFill } from '../SavedPasswordFill';
import { SavedPasswordSettings } from '../SavedPasswordSettings';

const origin = 'https://accounts.example.test:8443';
const alice: SavedLogin = { id: 'alice-id', origin, username: 'Alice@example.test' };
const bob: SavedLogin = { id: 'bob-id', origin, username: 'Bob@example.test' };
const crossWindowListeners = new Set<() => void>();
const browser = {
  listSavedLogins: vi.fn<() => Promise<SavedLoginList>>(),
  saveSavedLogin: vi.fn(),
  removeSavedLogin: vi.fn(),
  getSavedLoginFillOptions: vi.fn<() => Promise<SavedLoginFillOptions | null>>(),
  fillSavedLogin: vi.fn(),
  onBrowserDataChanged: (listener: () => void) => {
    crossWindowListeners.add(listener);
    return () => crossWindowListeners.delete(listener);
  },
};

beforeEach(() => {
  vi.resetAllMocks();
  vi.stubGlobal('browser', browser);
  browser.listSavedLogins.mockResolvedValue({ available: true, logins: [] });
  browser.getSavedLoginFillOptions.mockResolvedValue(null);
  browser.saveSavedLogin.mockResolvedValue(undefined);
  browser.removeSavedLogin.mockResolvedValue(undefined);
  browser.fillSavedLogin.mockResolvedValue(undefined);
  HTMLDialogElement.prototype.showModal = function () {
    this.open = true;
  };
  HTMLDialogElement.prototype.close = function () {
    this.open = false;
  };
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function renderSettings() {
  return render(
    <>
      <SavedPasswordSettings />
      <BrowserDialog />
    </>,
  );
}

function renderFill() {
  return render(
    <>
      <SavedPasswordFill origin={origin} />
      <BrowserDialog />
    </>,
  );
}

describe('device-local saved password settings', () => {
  it('lets a keyboard user review a login, then tab to either explicit action', async () => {
    const user = userEvent.setup();
    renderSettings();
    const add = await screen.findByRole('button', { name: 'Add login' });
    add.focus();
    await user.keyboard('{Enter}');
    await user.keyboard(origin);
    await user.tab();
    await user.keyboard(alice.username);
    await user.tab();
    await user.keyboard('dummy-keyboard-password');
    await user.keyboard('{Enter}');
    expect(document.activeElement?.textContent).toContain(origin);
    expect(browser.saveSavedLogin).not.toHaveBeenCalled();
    await user.tab();
    expect(document.activeElement?.textContent).toBe('Cancel');
    await user.tab();
    expect(document.activeElement?.textContent).toBe('Save login');
    await user.keyboard('{Enter}');
    expect(await screen.findByText('Login saved.')).toBeTruthy();
  });

  it('requires an HTTPS origin and explicit review before adding a password', async () => {
    renderSettings();
    expect(await screen.findByText('No saved logins yet.')).toBeTruthy();
    const add = screen.getByRole('button', { name: 'Add login' });
    add.focus();
    fireEvent.click(add);
    const form = screen.getByRole('dialog', { name: 'Add login' });
    const site = within(form).getByLabelText('HTTPS site');
    const username = within(form).getByLabelText('Username');
    const password = within(form).getByLabelText<HTMLInputElement>('Password');
    expect(document.activeElement).toBe(site);
    expect(password.type).toBe('password');
    fireEvent.change(site, { target: { value: 'http://accounts.example.test' } });
    fireEvent.change(username, { target: { value: alice.username } });
    fireEvent.change(password, { target: { value: 'test-password' } });
    expect(fireEvent.copy(password)).toBe(false);
    expect(fireEvent.cut(password)).toBe(false);
    fireEvent.click(within(form).getByRole('button', { name: 'Review login' }));
    expect(within(form).getByRole('alert').textContent).toContain('Enter an HTTPS site address');
    expect(browser.saveSavedLogin).not.toHaveBeenCalled();

    fireEvent.change(site, { target: { value: 'https://ACCOUNTS.example.test:8443/signin?x=1' } });
    fireEvent.click(within(form).getByRole('button', { name: 'Review login' }));
    expect(within(form).getByText(origin)).toBeTruthy();
    expect(within(form).getByText(alice.username)).toBeTruthy();
    expect(form.textContent).not.toContain('test-password');
    expect(browser.saveSavedLogin).not.toHaveBeenCalled();

    browser.saveSavedLogin.mockImplementation(async () => {
      expect(password.value).toBe('');
      browser.listSavedLogins.mockResolvedValue({ available: true, logins: [alice] });
    });
    fireEvent.click(within(form).getByRole('button', { name: 'Save login' }));
    expect(await screen.findByText('Login saved.')).toBeTruthy();
    expect(browser.saveSavedLogin).toHaveBeenCalledWith({
      site: origin,
      username: alice.username,
      password: 'test-password',
      replaceId: undefined,
    });
    expect(document.activeElement).toBe(add);
  });

  it('allows cancelling a replacement without writing and clears the password on close', async () => {
    browser.listSavedLogins.mockResolvedValue({ available: true, logins: [alice] });
    const view = renderSettings();
    fireEvent.click(await screen.findByRole('button', { name: /replace password for alice/i }));
    const form = screen.getByRole('dialog', { name: 'Replace password' });
    const password = within(form).getByLabelText<HTMLInputElement>('New password');
    expect(document.activeElement).toBe(password);
    fireEvent.change(password, { target: { value: 'test-replacement' } });
    fireEvent.click(within(form).getByRole('button', { name: 'Review login' }));
    expect(within(form).getByText('Replace the password for this saved login?')).toBeTruthy();
    fireEvent(form, new Event('cancel', { cancelable: true }));
    expect(browser.saveSavedLogin).not.toHaveBeenCalled();
    expect(password.value).toBe('');
    expect(screen.queryByRole('dialog')).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: /replace password for alice/i }));
    const field = screen.getByLabelText<HTMLInputElement>('New password');
    fireEvent.change(field, { target: { value: 'unsaved-replacement' } });
    view.unmount();
    expect(field.value).toBe('');
  });

  it('binds confirmation to the exact duplicate account and confirms before deletion', async () => {
    browser.listSavedLogins.mockResolvedValue({ available: true, logins: [bob, alice] });
    renderSettings();
    fireEvent.click(await screen.findByRole('button', { name: 'Add login' }));
    fireEvent.change(screen.getByLabelText('HTTPS site'), { target: { value: origin } });
    fireEvent.change(screen.getByLabelText('Username'), { target: { value: bob.username } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'dummy-replacement' } });
    fireEvent.click(screen.getByRole('button', { name: 'Review login' }));
    const editor = screen.getByRole('dialog', { name: 'Add login' });
    fireEvent.click(within(editor).getByRole('button', { name: 'Replace password' }));
    expect(await screen.findByText('Password replaced.')).toBeTruthy();
    expect(browser.saveSavedLogin).toHaveBeenCalledWith({
      site: origin,
      username: bob.username,
      password: 'dummy-replacement',
      replaceId: bob.id,
    });

    const deleteAction = screen.getByRole('button', { name: /delete login for bob/i });
    fireEvent.click(deleteAction);
    const confirmation = screen.getByRole('dialog', { name: 'Delete saved login?' });
    const cancel = within(confirmation).getByRole('button', { name: 'Cancel' });
    expect(document.activeElement).toBe(cancel);
    fireEvent.click(cancel);
    expect(browser.removeSavedLogin).not.toHaveBeenCalled();
    fireEvent.click(deleteAction);
    browser.removeSavedLogin.mockImplementation(async () => {
      browser.listSavedLogins.mockResolvedValue({ available: true, logins: [alice] });
    });
    fireEvent.click(
      within(screen.getByRole('dialog')).getByRole('button', { name: 'Delete login' }),
    );
    expect(await screen.findByText('Login deleted.')).toBeTruthy();
    expect(browser.removeSavedLogin).toHaveBeenCalledExactlyOnceWith(bob.id);
  });

  it('offers an actionable unavailable state and refreshes the metadata list across windows', async () => {
    browser.listSavedLogins.mockResolvedValue({ available: false, logins: [] });
    renderSettings();
    expect((await screen.findByRole('alert')).textContent).toContain('Unlock your Mac');
    expect(screen.queryByRole('button', { name: 'Add login' })).toBeNull();
    browser.listSavedLogins.mockResolvedValue({ available: true, logins: [] });
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
    expect(await screen.findByText('No saved logins yet.')).toBeTruthy();
    browser.listSavedLogins.mockResolvedValue({ available: true, logins: [alice] });
    act(() => crossWindowListeners.forEach((handler) => handler()));
    expect(await screen.findByText(alice.username)).toBeTruthy();
  });

  it('explains why an unprovisioned build cannot store a login', async () => {
    browser.listSavedLogins.mockResolvedValue({
      available: false,
      logins: [],
      reason: 'unprovisioned',
    });
    renderSettings();
    expect((await screen.findByRole('alert')).textContent).toContain('macOS Keychain provisioning');
    expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'Add login' })).toBeNull();
  });
});

describe('trusted toolbar password fill', () => {
  it('checks eligibility again on click and sends only the selected account and fresh request', async () => {
    browser.getSavedLoginFillOptions
      .mockResolvedValueOnce({ origin, logins: [alice], requestId: 'old' })
      .mockResolvedValue({ origin, logins: [alice, bob], requestId: 'fresh' });
    renderFill();
    fireEvent.click(await screen.findByRole('button', { name: 'Fill password' }));
    const chooser = await screen.findByRole('dialog', { name: 'Fill password' });
    expect(chooser.textContent).toContain(origin);
    expect(chooser.textContent).toContain('macOS will ask you to authenticate');
    expect(browser.fillSavedLogin).not.toHaveBeenCalled();
    fireEvent.click(within(chooser).getByRole('button', { name: bob.username }));
    await waitFor(() =>
      expect(browser.fillSavedLogin).toHaveBeenCalledExactlyOnceWith('fresh', bob.id),
    );
  });

  it('hides fill when Browser main has no exact-origin account', async () => {
    browser.getSavedLoginFillOptions.mockResolvedValue({
      origin: 'https://accounts.example.test',
      logins: [alice],
      requestId: 'other-port',
    });
    renderFill();
    await waitFor(() => expect(browser.getSavedLoginFillOptions).toHaveBeenCalled());
    expect(screen.queryByRole('button', { name: 'Fill password' })).toBeNull();
  });

  it('cancels the trusted consent dialog when its active page goes away', async () => {
    browser.getSavedLoginFillOptions.mockResolvedValue({
      origin,
      logins: [alice],
      requestId: 'request',
    });
    const view = renderFill();
    fireEvent.click(await screen.findByRole('button', { name: 'Fill password' }));
    expect(await screen.findByRole('dialog', { name: 'Fill password' })).toBeTruthy();
    view.rerender(<BrowserDialog />);
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(browser.fillSavedLogin).not.toHaveBeenCalled();
  });
});
