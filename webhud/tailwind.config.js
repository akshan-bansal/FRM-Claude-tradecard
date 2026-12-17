/** Colours are CSS variables (src/index.css) so the theme preference can switch them. */
const v = (name) => `rgb(var(--${name}) / <alpha-value>)`;

/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        carbon: v("carbon"),
        surface: { DEFAULT: v("surface"), raised: v("raised"), sunk: v("sunk") },
        line: v("line"),
        ink: { DEFAULT: v("ink"), muted: v("muted"), faint: v("faint") },
        electric: { DEFAULT: v("electric"), text: v("electric-text") },
        tele: v("tele"),
        good: v("good"),
        bad: { DEFAULT: v("bad"), text: v("bad-text") },
        caution: v("caution"),
      },
      fontFamily: {
        display: ["Sora", "'IBM Plex Sans'", "system-ui", "sans-serif"],
        sans: ["'IBM Plex Sans'", "system-ui", "sans-serif"],
        mono: ["'IBM Plex Mono'", "ui-monospace", "monospace"],
      },
      fontSize: { xs: ["12px", "16px"], sm: ["14px", "20px"], base: ["16px", "24px"] },
      maxWidth: { page: "1240px" },
    },
  },
  plugins: [],
};
