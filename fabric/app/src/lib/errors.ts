/** What people are shown in place of a technical error. */

// File paths, driver codes and stack traces mean nothing to a reviewer.
const TECHNICAL = /Errno|Traceback|ODBC|\/(lakehouse|home|tmp|mnt)\/|\b[A-Za-z]:\\/;

export function plainError(message: string): string {
  if (/permission (was |is )?denied|not authorized/i.test(message)) {
    return 'You do not have permission to do this.';
  }
  if (/database ran into an error/i.test(message)) {
    return 'The database refused this. You may not have permission to do it.';
  }
  if (/failed to fetch|networkerror/i.test(message)) {
    return 'Could not reach the server. Check your connection and try again.';
  }
  return TECHNICAL.test(message) ? 'Something went wrong on the server.' : message;
}

/** The message a run left behind, which may be whatever stopped the notebook. */
export function plainRunMessage(message: string): string {
  return TECHNICAL.test(message)
    ? 'The run stopped on an error. Open 05_app_job in Fabric Monitor for the details.'
    : message;
}
