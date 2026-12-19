import { ApiError, errorMessage } from '../../api/client';

/** The backend refuses to run files a preview may have changed until the owner accepts them. */
export const isUntrustedFilesError = (error: unknown) => error instanceof ApiError && error.code === 'untrusted_files';

/** The backend's reason, without its instruction to API clients. */
export const untrustedFilesReason = (error: unknown) => (errorMessage(error, '')).replace(/\s*To do so, send accept_untrusted_files[^.]*\./, '');
