// One component per row of contracts/webhud_routes.v1.json, keyed by the row's origin: the QuantPort page
// it replaces. tests/test_webhud_routes.py fails if a row has no page or a page has no row.
import type { ComponentType } from "react";
import type { RouteSpec } from "../lib/contract";
import Home from "../site/Home";
import { AboutPage, DevicePage, ModulesPage, PlatformPage, PricingPage, ResearchPage, SecurityPage, UseCasesPage } from "../site/pages";
import AcademyPage from "../academy/AcademyPage";
import Connect from "../access/Connect";
import Onboarding from "../access/Onboarding";
import { ForgotToken, ResetToken } from "../access/Password";
import Console from "../access/Console";
import Admin from "../access/Admin";
import Hud from "../app/Hud";
import Books, { AddBook } from "../app/Books";
import TradeDesk from "../app/TradeDesk";
import Settings from "../app/Settings";
import Options from "../app/Options";
import Hardware from "../app/Hardware";
import { MeterPage } from "../app/common";
import { AnalystDesk, Catalysts } from "../app/Analysts";
import { Alerts, Allocation, Bridge, Costs, Execution, Freshness, Intel, Lab, LedgerPage, Models, Providers, Replay } from "../app/modules";

export interface PageProps { route: RouteSpec }

export const PAGES: Record<string, ComponentType<PageProps>> = {
  "site/Home.tsx": Home,
  "site/pages.tsx#PlatformPage": PlatformPage,
  "site/pages.tsx#ModulesPage": ModulesPage,
  "site/pages.tsx#UseCasesPage": UseCasesPage,
  "site/pages.tsx#ResearchPage": ResearchPage,
  "academy/AcademyPage.tsx": AcademyPage,
  "site/PricingPage.tsx": PricingPage,
  "site/DevicePage.tsx": DevicePage,
  "site/pages.tsx#SecurityPage": SecurityPage,
  "site/pages.tsx#AboutPage": AboutPage,
  "pages/Login.tsx": Connect,
  "pages/Signup.tsx": Onboarding,
  "pages/Password.tsx#ForgotPassword": ForgotToken,
  "pages/Password.tsx#ResetPassword": ResetToken,
  "pages/Console.tsx": Console,
  "admin/AdminPage.tsx": Admin,
  "hud/Hud.tsx": Hud,
  "portfolio/PortfolioPage.tsx": Books,
  "portfolio/ImportPage.tsx": AddBook,
  "execution/ExecutionPage.tsx": Execution,
  "trade/TradeDeskPage.tsx": TradeDesk,
  "analysts/AnalystDeskPage.tsx": AnalystDesk,
  "analysts/CatalystsPage.tsx": Catalysts,
  "settings/SettingsPage.tsx": Settings,
  "settings/Billing.tsx": Costs,
  "analytics/RiskObservatory.tsx": MeterPage,
  "analytics/MatrixPages.tsx#CovariancePage": MeterPage,
  "analytics/MatrixPages.tsx#PcaPage": MeterPage,
  "analytics/FactorsPage.tsx": MeterPage,
  "analytics/OptionsPage.tsx": Options,
  "analytics/LabPage.tsx": Lab,
  "analytics/ModelOpsPage.tsx": Models,
  "viewpoint/RegimesPage.tsx": MeterPage,
  "viewpoint/VolatilityPage.tsx": MeterPage,
  "viewpoint/AlertsPage.tsx": Alerts,
  "viewpoint/CorrelationsPage.tsx": MeterPage,
  "viewpoint/SignalsPage.tsx": MeterPage,
  "viewpoint/BacktesterPage.tsx": MeterPage,
  "viewpoint/NewsOverlayPage.tsx": Intel,
  "simulations/MonteCarloPage.tsx": MeterPage,
  "simulations/ReplayPage.tsx": Replay,
  "simulations/StressPage.tsx": MeterPage,
  "simulations/OptimisePage.tsx": Allocation,
  "data/ProvidersPage.tsx": Providers,
  "data/FreshnessPage.tsx": Freshness,
  "data/BridgePage.tsx": Bridge,
  "data/SyncPage.tsx": LedgerPage,
  "data/MacroPage.tsx": MeterPage,
  "hardware/HardwarePage.tsx": Hardware,
};
