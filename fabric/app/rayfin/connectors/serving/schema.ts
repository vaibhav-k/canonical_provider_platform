import type { GraphQLBackedConnector } from '@microsoft/rayfin-connector-fabric-graphql';
import type { ConnectorConfig } from '@microsoft/rayfin-connectors';

import { ProviderSite } from './ProviderSite.js';
import { Fact } from './Fact.js';
import { ReviewItem } from './ReviewItem.js';
import { Decision } from './Decision.js';
import { Upload } from './Upload.js';
import { UploadRow } from './UploadRow.js';
import { Job } from './Job.js';
import { SourceRecord } from './SourceRecord.js';

export { ProviderSite } from './ProviderSite.js';
export { Fact } from './Fact.js';
export { ReviewItem } from './ReviewItem.js';
export { Decision } from './Decision.js';
export { Upload } from './Upload.js';
export { UploadRow } from './UploadRow.js';
export { Job } from './Job.js';
export { SourceRecord } from './SourceRecord.js';

export const connectorConfig = {
  connector: 'fabric-sqldatabase',
  operations: ['read', 'create', 'delete'],
  entities: {
    ProviderSite,
    Fact,
    ReviewItem,
    Decision,
    Upload,
    UploadRow,
    Job,
    SourceRecord,
  },
} as const satisfies ConnectorConfig;

export type ServingSchema = GraphQLBackedConnector<
  {
    ProviderSite: typeof ProviderSite;
    Fact: typeof Fact;
    ReviewItem: typeof ReviewItem;
    Decision: typeof Decision;
    Upload: typeof Upload;
    UploadRow: typeof UploadRow;
    Job: typeof Job;
    SourceRecord: typeof SourceRecord;
  },
  typeof connectorConfig
>;
