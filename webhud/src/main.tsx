import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import { SessionProvider } from "./lib/session";
import { PrefsProvider } from "./lib/prefs";
import { AppRoutes } from "./routes";
import "./index.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter>
      <SessionProvider>
        <PrefsProvider>
          <AppRoutes />
        </PrefsProvider>
      </SessionProvider>
    </BrowserRouter>
  </StrictMode>,
);
