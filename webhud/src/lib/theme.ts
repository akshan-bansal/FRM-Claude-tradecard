// Two surfaces, two themes. The public site and the sign-in and onboarding pages draw in the day theme
// (light); the app draws in the space theme (dark) unless the person chose otherwise in Settings.
// The WebHUD stamps the right one into <html> before the first paint (webhud_app._index), and these
// hooks keep it right when the router moves between the two surfaces without a reload.
import { useLayoutEffect } from "react";
import { usePrefs } from "./prefs";
import type { Prefs } from "./types";

type Theme = Prefs["theme"];

function setTheme(theme: Theme) {
  const root = document.documentElement;
  if (theme === "system") root.removeAttribute("data-theme");
  else root.setAttribute("data-theme", theme);
}

/** The consumer site: always the day theme, whatever the app is set to. */
export function useDayTheme() {
  useLayoutEffect(() => { setTheme("light"); }, []);
}

/** The app: the person's saved theme, space (dark) by default. */
export function useSpaceTheme() {
  const { prefs } = usePrefs();
  useLayoutEffect(() => { setTheme(prefs.theme); }, [prefs.theme]);
}
