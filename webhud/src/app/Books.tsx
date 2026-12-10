import { useResource } from "../lib/api";
import { usePrefs } from "../lib/prefs";
import { when, withUnit } from "../lib/format";
import type { Books as BooksBody } from "../lib/types";
import { bookLabel } from "../shell/AppShell";
import { Badge, Command, Empty, ErrorState, Loading, PageHeader, Panel } from "../components/ui";
import { MeterGrid } from "../components/MeterChart";
import type { PageProps } from "../pages";

export function BookCards({ only }: { only?: string | null }) {
  const r = useResource<BooksBody>("/v1/books", 20000);
  if (r.error) return <ErrorState error={r.error} onRetry={r.reload} what="The books" />;
  if (!r.data) return <Loading label="Reading the books" />;
  const books = only ? r.data.books.filter((b) => b.session_id === only) : r.data.books;
  if (!books.length) {
    return <Empty title="No book on this WebHUD">{r.data.notes.join(" ")} A book appears when a session the engine ran has a journal under the state directory.</Empty>;
  }
  return (
    <div className="flex flex-col gap-4">
      {books.map((b) => {
        const readings = Object.entries(b.meters.readings ?? {});
        return (
          <Panel key={b.session_id} corners title={bookLabel(b).split(" · ")[0]} meta={<>Session <span className="font-mono">{b.session_id}</span> · in {b.currency}</>}
            actions={<Badge tone={b.mode === "UNREADABLE" ? "bad" : /LIVE|MONEY/i.test(b.mode) ? "caution" : "info"}>{b.mode}</Badge>}>
            {readings.length ? (
              <div className="table-wrap"><table className="data-table">
                <thead><tr><th>Meter</th><th className="num">Reading</th><th>Status</th><th>As of</th><th>Source</th></tr></thead>
                <tbody>{readings.map(([id, rd]) => (
                  <tr key={id}>
                    <td className="font-mono">{id}</td>
                    <td className="num">{withUnit(rd.value, rd.unit === "account currency" ? b.currency : rd.unit)}</td>
                    <td><Badge tone={rd.status === "LIVE" || rd.status === "OK" ? "good" : rd.status === "STALE" ? "caution" : "neutral"}>{rd.status}</Badge></td>
                    <td className="whitespace-nowrap">{when(rd.as_of)}</td>
                    <td className="max-w-[260px] truncate font-mono text-xs text-ink-muted" title={rd.reason || rd.source}>{rd.source}</td>
                  </tr>
                ))}</tbody>
              </table></div>
            ) : <p className="meta">{(b.meters.notes ?? []).join(" ") || "This book's journal has no readings yet."}</p>}
          </Panel>
        );
      })}
      <p className="meta">{r.data.notes.join(" ")}</p>
    </div>
  );
}

export default function Books({ route }: PageProps) {
  const { prefs } = usePrefs();
  return (
    <>
      <PageHeader title={route.title} question={route.question} note={route.note} />
      <BookCards />
      <MeterGrid ids={route.meters} title="Portfolio meters" note={prefs.default_book ? `The meters read the WebHUD's own session; the picker above chooses which book opens first.` : undefined} />
    </>
  );
}

export function AddBook({ route }: PageProps) {
  const r = useResource<BooksBody>("/v1/books");
  return (
    <>
      <PageHeader title={route.title} question={route.question} note={route.note} />
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Panel title="Run a paper session" corners>
          <div className="flex flex-col gap-3">
            <p className="text-sm text-ink-muted">Crypto on Kraken, around the clock:</p>
            <Command>python scripts/paper_kraken.py --interval 60</Command>
            <p className="text-sm text-ink-muted">Equities and derivatives on an IB paper login:</p>
            <Command>python scripts/paper_ib.py --interval 60</Command>
            <p className="meta">Each run journals under state/ with its own session id. A WebHUD started with --book lists several books on one port.</p>
          </div>
        </Panel>
        <Panel title="On this WebHUD now">
          {r.error && <ErrorState error={r.error} onRetry={r.reload} />}
          {!r.data && !r.error && <Loading />}
          {r.data && (r.data.books.length
            ? <ul className="divide-y divide-line text-sm">{r.data.books.map((b) => <li key={b.session_id} className="flex justify-between gap-2 py-2"><span>{bookLabel(b)}</span><span className="font-mono text-xs text-ink-muted">{b.session_id}</span></li>)}</ul>
            : <p className="meta">No book yet.</p>)}
          <p className="meta mt-3">Positions are never imported from a file: a book is only what a session the engine ran wrote down.</p>
        </Panel>
      </div>
    </>
  );
}
