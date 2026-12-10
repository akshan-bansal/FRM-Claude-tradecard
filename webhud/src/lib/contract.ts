// The one list of pages: contracts/webhud_routes.v1.json. The WebHUD serves index.html for exactly
// these paths (webhud_app.py) and tests/test_webhud_routes.py holds both sides to it.
import raw from "../../../contracts/webhud_routes.v1.json";

export type Scope = "public" | "read" | "full";
export type Section = "site" | "access" | "app";

export interface RouteSpec {
  path: string;
  title: string;
  section: Section;
  module?: string;
  scope: Scope;
  question: string;
  reads: string[];
  meters: string[];
  origin: string;
  note?: string;
}

export interface ModuleSpec { id: string; title: string; path: string }

export interface Contract {
  contract: string;
  version: string;
  about: string;
  scopes: Record<Scope, string>;
  modules: ModuleSpec[];
  routes: RouteSpec[];
}

export const CONTRACT = raw as Contract;
export const ROUTES = CONTRACT.routes;
export const MODULES = CONTRACT.modules;

const byPath = new Map(ROUTES.map((r) => [r.path, r]));

export function routeFor(path: string): RouteSpec {
  const r = byPath.get(path);
  if (!r) throw new Error(`No route ${path} in the WebHUD route contract`);
  return r;
}

export function moduleRoutes(moduleId: string): RouteSpec[] {
  return ROUTES.filter((r) => r.module === moduleId);
}

export const SITE_ROUTES = ROUTES.filter((r) => r.section === "site");
