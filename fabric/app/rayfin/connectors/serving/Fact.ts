import { entity, int, text, role } from '@microsoft/rayfin-core';
import { Source } from '@microsoft/rayfin-connectors';

@role('authenticated', ['read'])
@entity()
export class Fact extends Source({
  schema: 'app',
  table: 'fact',
  primaryKey: ['provider_id', 'fact_no'],
}) {
  @text() provider_id!: string;
  @int() fact_no!: number;
  @text() site!: string;
  @text() field!: string;
  @text() value!: string;
  @text() source_system!: string;
  @text() source_date!: string;
  @text() confidence!: string;
  @text() band!: string;
}
