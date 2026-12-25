/** The app database and the start function, reached through Rayfin. */
import { browserSession } from '@microsoft/rayfin-auth';
import {
  ensureSignedInWithFabric,
  initEmbeddedAuth,
  type FabricAuthOptions,
} from '@microsoft/rayfin-auth-provider-fabric';
import { RayfinClient, resolveRayfinConfig } from '@microsoft/rayfin-client';
import { connectorsService } from '@microsoft/rayfin-connectors';
import { functionsService } from '@microsoft/rayfin-functions';

import { connectorConfig, type ServingSchema } from '../../rayfin/connectors/serving/schema';
import type { AppFunctionsSchema } from '../../rayfin/functions/src/types';
import type { UploadRecord } from '../lib/records';
import type { Api } from './api';

export interface Session {
  api: Api;
  /** Sign in without a prompt, inside the Fabric portal or from an earlier visit. */
  resume(): Promise<boolean>;
  /** Sign in through a Fabric window; call from a click. */
  signIn(): Promise<boolean>;
}

const PAGE = 500;

interface Page<T> {
  items: T[];
  hasNextPage: boolean;
  endCursor?: string;
}

/** Every row of a query; the service returns at most one page at a time. */
async function all<T>(page: (after?: string) => Promise<Page<T>>): Promise<T[]> {
  const rows: T[] = [];
  let after: string | undefined;
  do {
    const next = await page(after);
    rows.push(...next.items);
    after = next.hasNextPage ? next.endCursor : undefined;
  } while (after);
  return rows;
}

function setting(name: string, value: string | undefined): string {
  if (!value) throw new Error(`${name} is not set. Deploy with "npx rayfin up".`);
  return value;
}

export async function connect(): Promise<Session> {
  const env = import.meta.env;
  const apiUrl = setting('VITE_RAYFIN_API_URL', env.VITE_RAYFIN_API_URL);
  const resolved = await resolveRayfinConfig({
    apiUrl: apiUrl.endsWith('/') ? apiUrl : `${apiUrl}/`,
    publishableKey: setting('VITE_RAYFIN_PUBLISHABLE_KEY', env.VITE_RAYFIN_PUBLISHABLE_KEY),
    workspaceId: env.VITE_FABRIC_WORKSPACE_ID,
    itemId: env.VITE_FABRIC_ITEM_ID,
    portalUrl: env.VITE_FABRIC_PORTAL_URL,
  });
  const client = RayfinClient.create({
    baseUrl: resolved.baseUrl!,
    publishableKey: resolved.publishableKey!,
    runtimeConfig: resolved.runtimeConfig,
    auth: browserSession({ storage: true }),
    services: {
      connectors: connectorsService<{ serving: ServingSchema }>({
        configs: { serving: connectorConfig },
      }),
      functions: functionsService<AppFunctionsSchema>(),
    },
  });
  const { workspaceId, itemId, portalUrl, tenantId } = client.runtimeConfig ?? {};
  const options: FabricAuthOptions = {
    workspaceId: setting('VITE_FABRIC_WORKSPACE_ID', workspaceId),
    projectId: setting('VITE_FABRIC_ITEM_ID', itemId),
    fabricPortalUrl: setting('VITE_FABRIC_PORTAL_URL', portalUrl),
    tenantId,
    returnOrigin: window.location.origin,
  };
  const db = client.connectors.serving;

  const api: Api = {
    search: (filter) => {
      const query = db.ProviderSite.select([
        'provider_id',
        'location_id',
        'npi',
        'name',
        'specialty',
        'address',
        'city',
        'state',
        'zip',
        'phone',
        'accepting_new_patients',
      ]).orderBy({ name: 'asc' });
      // Addresses, not providers: enough of them to fill the list once grouped.
      return (filter ? query.where(filter) : query).first(PAGE).execute();
    },
    facts: (providerId) =>
      all((after) => {
        const query = db.Fact.select([
          'provider_id',
          'fact_no',
          'site',
          'field',
          'value',
          'source_system',
          'source_date',
          'confidence',
          'band',
        ])
          .where({ provider_id: { eq: providerId } })
          .orderBy({ fact_no: 'asc' })
          .first(PAGE);
        return (after ? query.after(after) : query).executePaginated();
      }),
    reviewItems: () =>
      all((after) => {
        const query = db.ReviewItem.select([
          'item_id',
          'npi',
          'name',
          'address',
          'city',
          'state',
          'phone',
          'specialty',
          'source_system',
          'reason',
          'candidates',
        ])
          .orderBy({ item_id: 'asc' })
          .first(PAGE);
        return (after ? query.after(after) : query).executePaginated();
      }),
    decisions: () =>
      all((after) => {
        const query = db.Decision.select([
          'item_id',
          'decision',
          'chosen_id',
          'reviewer',
          'decided_at',
          'error',
        ])
          .orderBy({ item_id: 'asc' })
          .first(PAGE);
        return (after ? query.after(after) : query).executePaginated();
      }),
    decide: async (decision) => {
      await db.Decision.create(decision);
    },
    removeDecision: async (itemId) => {
      await db.Decision.delete({ item_id: itemId });
    },
    sourceRecords: (recordIds) =>
      db.SourceRecord.select([
        'record_id',
        'name',
        'address',
        'city',
        'state',
        'source_system',
        'source_date',
        'details',
      ])
        .where({ record_id: { in: recordIds } })
        .first(recordIds.length)
        .execute(),
    waitingRecords: async () => {
      const uploads = await all((after) => {
        const query = db.Upload.select(['upload_id', 'row_count', 'job_id'])
          .where({ job_id: { isNull: true } })
          .orderBy({ upload_id: 'asc' })
          .first(PAGE);
        return (after ? query.after(after) : query).executePaginated();
      });
      const records: UploadRecord[] = [];
      for (const upload of uploads) {
        const rows = await api.rowsOf(upload.upload_id);
        // A half-sent upload is never run, so it replaces nothing.
        if (rows.length === upload.row_count) {
          records.push(...rows.map((r) => JSON.parse(r.payload) as UploadRecord));
        }
      }
      return records;
    },
    uploadList: async () => {
      const uploads = await all((after) => {
        const query = db.Upload.select(['upload_id', 'created_at'])
          .orderBy({ created_at: 'desc' })
          .first(PAGE);
        return (after ? query.after(after) : query).executePaginated();
      });
      return uploads.map((u) => u.upload_id);
    },
    rowsOf: (uploadId) =>
      all((after) => {
        const query = db.UploadRow.select(['upload_id', 'row_no', 'payload', 'error'])
          .where({ upload_id: { eq: uploadId } })
          .orderBy({ row_no: 'asc' })
          .first(PAGE);
        return (after ? query.after(after) : query).executePaginated();
      }),
    createUpload: async (upload) => {
      await db.Upload.create(upload);
    },
    createUploadRow: async (row) => {
      await db.UploadRow.create(row);
    },
    uploadTaken: async (uploadId) => {
      const rows = await db.Upload.select(['upload_id', 'job_id'])
        .where({ upload_id: { eq: uploadId } })
        .first(1)
        .execute();
      return Boolean(rows[0]?.job_id);
    },
    rejectedRows: (uploadId) =>
      all((after) => {
        const query = db.UploadRow.select(['upload_id', 'row_no', 'payload', 'error'])
          .where({ upload_id: { eq: uploadId }, error: { isNull: false } })
          .orderBy({ row_no: 'asc' })
          .first(PAGE);
        return (after ? query.after(after) : query).executePaginated();
      }),
    latestJob: async () => {
      const rows = await db.Job.select(['job_id', 'kind', 'status', 'message'])
        .orderBy({ created_at: 'desc' })
        .first(1)
        .execute();
      return rows[0];
    },
    createRefreshJob: async (jobId) => {
      await db.Job.create({ job_id: jobId, kind: 'refresh' });
    },
    startJob: async () => {
      await client.functions.start_job.invoke();
    },
  };

  return {
    api,
    resume: async () => {
      const session = await initEmbeddedAuth(client.auth, options);
      return Boolean(
        session?.isAuthenticated ?? client.auth.getSession().isAuthenticated,
      );
    },
    signIn: async () => (await ensureSignedInWithFabric(client.auth, options)).isAuthenticated,
  };
}
