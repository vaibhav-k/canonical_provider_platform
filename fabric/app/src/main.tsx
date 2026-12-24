import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';

import { App } from './App';
import { connect } from './services/rayfin';
import './main.css';

const root = createRoot(document.getElementById('root')!);

connect().then(
  (session) =>
    root.render(
      <StrictMode>
        <App session={session} />
      </StrictMode>,
    ),
  (error: unknown) =>
    root.render(<p className="problem">{error instanceof Error ? error.message : String(error)}</p>),
);
