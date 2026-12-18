// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';

import type { AppUpdateSnapshot } from '../../shared/ipc';
import { BrowserChrome } from './BrowserChrome';

const available: AppUpdateSnapshot = {
  status: 'available',
  enabled: true,
  currentVersion: '0.1.4',
  channel: 'stable',
  automaticChecks: true,
  candidate: {
    version: '0.1.7',
    approvalId: 'approved-candidate',
    sizeBytes: 100,
    unpackedSizeBytes: 200,
    requiredFreeBytes: 300,
  },
};

function renderUpdate() {
  let onUpdate: ((update: AppUpdateSnapshot) => void) | undefined;
  const never = new Promise<never>(() => undefined);
  let finishDownload: ((update: AppUpdateSnapshot) => void) | undefined;
  const download = vi.fn(
    () =>
      new Promise<AppUpdateSnapshot>((resolve) => {
        finishDownload = resolve;
      }),
  );
  const check = vi.fn(() => never);
  const restart = vi.fn(() => never);
  const browser = {
    getAppUpdate: async () => available,
    onAppUpdateStateChanged(listener: typeof onUpdate) {
      onUpdate = listener;
      return () => {
        onUpdate = undefined;
      };
    },
    downloadAppUpdate: download,
    checkForAppUpdate: check,
    restartToInstallAppUpdate: restart,
  };
  vi.stubGlobal(
    'browser',
    new Proxy(browser, {
      get(target, property) {
        if (Reflect.has(target, property)) return Reflect.get(target, property);
        if (typeof property === 'string' && property.startsWith('on')) return () => () => undefined;
        return () => never;
      },
    }),
  );
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      disconnect() {}
    },
  );
  render(<BrowserChrome />);
  return {
    download,
    check,
    restart,
    publish: (update: Partial<AppUpdateSnapshot>) =>
      act(() => onUpdate?.({ ...available, ...update })),
    finishDownload: (update: Partial<AppUpdateSnapshot>) =>
      act(async () => {
        finishDownload?.({ ...available, ...update });
      }),
  };
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it('keeps the approved download visible immediately, while browsing, and in Settings', async () => {
  const update = renderUpdate();
  const availableDialog = await screen.findByRole('dialog', {
    name: 'Application update available',
  });
  fireEvent.click(within(availableDialog).getByRole('button', { name: 'Download update' }));
  const progressDialog = screen.getByRole('dialog', { name: 'Application update progress' });
  expect(within(progressDialog).getByRole('status').textContent).toBe('Starting update download…');
  expect(update.download).toHaveBeenCalledExactlyOnceWith('0.1.7', false, 'approved-candidate');

  update.publish({
    status: 'downloading',
    progress: { transferredBytes: 42, totalBytes: 100, percent: 42 },
  });
  expect(within(progressDialog).getByRole('progressbar').getAttribute('aria-valuenow')).toBe('42');
  fireEvent.click(within(progressDialog).getByRole('button', { name: 'Continue browsing' }));
  expect(screen.queryByRole('dialog', { name: 'Application update progress' })).toBeNull();
  expect(screen.getByRole('button', { name: 'Downloading update · 42%' })).toBeTruthy();

  fireEvent.click(screen.getByRole('button', { name: 'Browser menu' }));
  fireEvent.click(screen.getByRole('menuitem', { name: 'Downloading update · 42%' }));
  const reopened = screen.getByRole('dialog', { name: 'Application update progress' });
  update.publish({
    status: 'downloading',
    progress: { transferredBytes: 100, totalBytes: 100, percent: 100 },
  });
  expect(within(reopened).getByRole('status').textContent).toBe('Verifying update…');
  fireEvent.click(within(reopened).getByRole('button', { name: 'Update settings' }));
  const settings = screen.getByRole('region', { name: 'Application updates' });
  expect(within(settings).getByRole('status').textContent).toBe('Verifying update…');
  expect(update.check).not.toHaveBeenCalled();

  update.publish({ status: 'ready' });
  const ready = screen.getByRole('dialog', { name: 'Application update ready' });
  expect(within(ready).getByRole('button', { name: 'Restart and install' })).toBeTruthy();
  expect(update.restart).not.toHaveBeenCalled();
});

it('preserves a background download failure and exposes retry only for a valid candidate', async () => {
  const update = renderUpdate();
  const availableDialog = await screen.findByRole('dialog', {
    name: 'Application update available',
  });
  fireEvent.click(within(availableDialog).getByRole('button', { name: 'Download update' }));
  const progressDialog = screen.getByRole('dialog', { name: 'Application update progress' });
  fireEvent.click(within(progressDialog).getByRole('button', { name: 'Continue browsing' }));

  const error = { code: 'UPDATE_DOWNLOAD_FAILED', message: 'The update download failed.' };
  update.publish({ status: 'error', error });
  await update.finishDownload({ status: 'error', error });
  expect(screen.queryByRole('dialog', { name: 'Application update failed' })).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Update failed' }));
  const failure = screen.getByRole('dialog', { name: 'Application update failed' });
  expect(within(failure).getByRole('alert').textContent).toBe(error.message);
  expect(within(failure).getByRole('button', { name: 'Retry download' })).toBeTruthy();

  update.publish({
    status: 'error',
    error,
    candidate: { ...available.candidate!, approvalId: undefined },
  });
  expect(within(failure).queryByRole('button', { name: 'Retry download' })).toBeNull();

  update.publish({ status: 'error', error });
  fireEvent.click(within(failure).getByRole('button', { name: 'Retry download' }));
  expect(update.download).toHaveBeenLastCalledWith('0.1.7', false, 'approved-candidate');
  expect(update.download).toHaveBeenCalledTimes(2);
  expect(screen.getByRole('dialog', { name: 'Application update progress' })).toBeTruthy();
});
