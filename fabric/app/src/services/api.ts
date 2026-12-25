/** What the screens need from the app database. */
import type { UploadRecord } from '../lib/records';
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
  npi: string;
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
  decision?: string;
  chosen_id?: string;
  reviewer?: string;
  decided_at?: string | Date;
}

/** A record the last run holds. */
export interface HeldRecord {
  record_id: string;
  name: string;
  address: string;
  city: string;
  state: string;
  source_system: string;
  source_date: string;
  /** The other values as JSON; empty for a record published before 0.7.6. */
  details: string;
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
  /** Delete a decision; the next run takes it back. */
  removeDecision(itemId: string): Promise<void>;
  /** The held records that have one of these ids; at most 100 ids. */
  sourceRecords(recordIds: string[]): Promise<HeldRecord[]>;
  /** The rows of complete uploads that no run has taken in. */
  waitingRecords(): Promise<UploadRecord[]>;
  /** Every upload's id, newest first. */
  uploadList(): Promise<string[]>;
  rowsOf(uploadId: string): Promise<UploadRow[]>;
  createUpload(upload: NewUpload): Promise<void>;
  createUploadRow(row: NewUploadRow): Promise<void>;
  /** Whether a run has taken the upload in. */
  uploadTaken(uploadId: string): Promise<boolean>;
  rejectedRows(uploadId: string): Promise<UploadRow[]>;
  latestJob(): Promise<Job | undefined>;
  createRefreshJob(jobId: string): Promise<void>;
  startJob(): Promise<void>;
}
