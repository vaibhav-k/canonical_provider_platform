import { entity, text, role } from '@microsoft/rayfin-core';
import { Source } from '@microsoft/rayfin-connectors';

@role('authenticated', ['read'])
@entity()
export class ReviewItem extends Source({
  schema: 'app',
  table: 'review_item',
  primaryKey: ['item_id'],
}) {
  @text() item_id!: string;
  @text() npi!: string;
  @text() name!: string;
  @text() address!: string;
  @text() city!: string;
  @text() state!: string;
  @text() phone!: string;
  @text() specialty!: string;
  @text() source_system!: string;
  @text() reason!: string;
  @text() candidates!: string;
}
