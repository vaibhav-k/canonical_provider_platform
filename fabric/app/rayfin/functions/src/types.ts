/**
 * The functions the app can call. The Rayfin CLI regenerates this file from
 * `function_app.ts`; it must not import Node packages.
 */
export type AppFunctionsSchema = {
  start_job: {
    input: Record<string, never>;
    output: string;
  };
};
