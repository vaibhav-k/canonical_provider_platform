import { entity, text, role } from '@microsoft/rayfin-core';
import { Source } from '@microsoft/rayfin-connectors';

@role('authenticated', ['read'])
@entity()
export class SourceRecord extends Source({
  schema: 'app',
  table: 'source_record',
  primaryKey: ['record_id'],
}) {
  @text() record_id!: string;
  @text() name!: string;
  @text() address!: string;
  @text() city!: string;
  @text() state!: string;
  @text() source_system!: string;
  @text() source_date!: string;
  @text() details!: string;
}
