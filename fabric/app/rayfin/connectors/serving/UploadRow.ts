import { entity, int, text, role } from '@microsoft/rayfin-core';
import { Source } from '@microsoft/rayfin-connectors';

@role('authenticated', ['read'])
@role('authenticated', ['create'], { exclude: ['error'] })
@entity()
export class UploadRow extends Source({
  schema: 'app',
  table: 'upload_row',
  primaryKey: ['upload_id', 'row_no'],
}) {
  @text() upload_id!: string;
  @int() row_no!: number;
  @text() payload!: string;
  @text({ optional: true }) error?: string;
}
