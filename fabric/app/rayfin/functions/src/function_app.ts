import {
  AudienceType,
  UserDataFunctions,
  type RayfinContext,
} from '@microsoft/fabric-user-data-functions';

// Not secrets: the IDs in the URL of notebook 05_app_job. Fill in before deploying.
const WORKSPACE_ID = '31fce7d9-cb94-44e1-8243-f747c7115471';
const NOTEBOOK_ID = 'e3fa60f9-8fe3-439a-9636-aca6d0a18dc7';

const udf = new UserDataFunctions();

// Takes nothing from the browser, so a caller can only start this one notebook.
udf.func(
  'start_job',
  async (
    ctx: RayfinContext<Record<string, never>, AudienceType.Fabric>,
  ): Promise<string> => {
    const url =
      `https://api.fabric.microsoft.com/v1/workspaces/${WORKSPACE_ID}` +
      `/notebooks/${NOTEBOOK_ID}/jobs/execute/instances?jobType=RunNotebook`;
    const response = await fetch(url, {
      method: 'POST',
      headers: { Authorization: `Bearer ${ctx.Tokens.Fabric}` },
    });
    if (!response.ok) {
      throw new Error(`Fabric refused to start the notebook (${response.status})`);
    }
    return 'started';
  },
  [],
);
