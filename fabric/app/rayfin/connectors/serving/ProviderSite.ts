import { entity, text, role } from '@microsoft/rayfin-core';
import { Source } from '@microsoft/rayfin-connectors';

@role('authenticated', ['read'])
@entity()
export class ProviderSite extends Source({
  schema: 'app',
  table: 'provider_site',
  primaryKey: ['provider_id', 'location_id'],
}) {
  @text() provider_id!: string;
  @text() npi!: string;
  @text() name!: string;
  @text() specialty!: string;
  @text() address!: string;
  @text() city!: string;
  @text() state!: string;
  @text() zip!: string;
  @text() phone!: string;
  @text() accepting_new_patients!: string;
  @text() location_id!: string;
}
