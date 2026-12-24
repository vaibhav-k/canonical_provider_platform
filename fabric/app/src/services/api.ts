/** What the screens need from the app database. */
import type { Filter } from '../lib/search';

export interface Site {
  provider_id: string;
  location_id: string;
  npi: string;
  name: string;
  specialty: string;
  address: string;
  city: string;
  state: string;
  zip: string;
  phone: string;
  accepting_new_patients: string;
}

export interface Fact {
  provider_id: string;
  fact_no: number;
  site: string;
  field: string;
  value: string;
  source_system: string;
  source_date: string;
  confidence: string;
  band: string;
}

export interface ReviewItem {
  item_id: string;
  name: string;
  address: string;
  city: string;
  state: string;
  phone: string;
  specialty: string;
  source_system: string;
  reason: string;
  candidates: string;
}

export interface NewDecision {
  item_id: string;
  decision: 'match' | 'new_provider';
  chosen_id: string;
  note: string;
}

export interface Decided {
  item_id: string;
  error?: string | null;
}

export interface NewUpload {
  upload_id: string;
  file_name: string;
  row_count: number;
}

export interface NewUploadRow {
  upload_id: string;
  row_no: number;
  payload: string;
}

export interface UploadRow extends NewUploadRow {
  error?: string | null;
}

export interface Job {
  job_id: string;
  kind: string;
  status: string;
  message: string;
}

export interface Api {
  search(filter: Filter | undefined): Promise<Site[]>;
  facts(providerId: string): Promise<Fact[]>;
  reviewItems(): Promise<ReviewItem[]>;
  decisions(): Promise<Decided[]>;
  decide(decision: NewDecision): Promise<void>;
  createUpload(upload: NewUpload): Promise<void>;
  createUploadRow(row: NewUploadRow): Promise<void>;
  /** Whether a run has taken the upload in. */
  uploadTaken(uploadId: string): Promise<boolean>;
  rejectedRows(uploadId: string): Promise<UploadRow[]>;
  latestJob(): Promise<Job | undefined>;
  createRefreshJob(jobId: string): Promise<void>;
  startJob(): Promise<void>;
}
