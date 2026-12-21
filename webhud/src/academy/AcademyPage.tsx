// /academy: OOP logic and solution tasks along the order path. Public and static: it reads no WebHUD route
// and sends nothing. Tracks open in sequence, and progress lasts until the page is reloaded.
import { useState } from "react";
import { useSearchParams } from "react-router-dom";
import { Button, Empty, Notice, TabPanel, Tabs } from "../components/ui";
import type { PageProps } from "../pages";
import { TASKS, TRACKS, tasksIn, type Track } from "./model";
import { TaskCard } from "./TaskCard";

// Outside the component so that moving between pages of the app does not lose it.
let remembered: ReadonlySet<string> = new Set();

export default function AcademyPage({ route }: PageProps) {
  const [solved, setSolved] = useState(remembered);
  const [params, setParams] = useSearchParams();

  const count = (track: Track) => tasksIn(track.id).filter((t) => solved.has(t.id)).length;
  const complete = (track: Track) => count(track) === tasksIn(track.id).length;
  const firstOpen = TRACKS.findIndex((t) => !complete(t));
  const unlocked = (index: number) => firstOpen === -1 || index <= firstOpen;

  const index = Math.max(0, TRACKS.findIndex((t) => t.id === params.get("track")));
  const track = TRACKS[index];
  const next = TRACKS[index + 1];
  const total = TASKS.filter((t) => solved.has(t.id)).length;

  const open = (id: string) => setParams({ track: id }, { replace: true });
  const solve = (id: string) => setSolved((before) => (remembered = new Set(before).add(id)));

  return (
    <article className="mx-auto max-w-3xl px-4 pb-6 pt-12">
      <p className="text-sm font-medium text-tele">{route.title}</p>
      <h1 className="mt-2 font-display text-4xl font-semibold leading-[1.08] tracking-tight">Reason it through, one stage at a time</h1>
      <p className="mt-4 text-base text-ink-muted">
        {route.question}. Solve a track to open the next one. Answers are checked in your browser, nothing is sent, and progress resets if you reload.
      </p>

      <div className="mt-8">
        <p className="meta" id="academy-progress">{total} of {TASKS.length} solved</p>
        <div className="mt-1 h-2 overflow-hidden rounded-full border border-line bg-surface-sunk" role="progressbar" aria-labelledby="academy-progress"
          aria-valuemin={0} aria-valuemax={TASKS.length} aria-valuenow={total}>
          <div className="h-full bg-electric" style={{ width: `${(100 * total) / TASKS.length}%` }} />
        </div>
      </div>

      <div className="mt-6">
        <Tabs label="Tracks" value={track.id} onChange={open}
          tabs={TRACKS.map((t, i) => ({ id: t.id, label: unlocked(i) ? `${t.title} ${count(t)}/${tasksIn(t.id).length}` : `${t.title} (locked)` }))} />
        <TabPanel id={track.id}>
          {unlocked(index) ? (
            <div className="flex flex-col gap-4">
              <p className="text-sm text-ink-muted">{track.idea}</p>
              {tasksIn(track.id).map((task, i) => (
                <TaskCard key={task.id} number={i + 1} task={task} solved={solved.has(task.id)} onSolved={solve} />
              ))}
              {complete(track) && (
                <Notice tone="success" title={next ? "Track complete" : "Academy complete"}>
                  {next
                    ? <Button className="mt-1" onClick={() => open(next.id)}>Open {next.title}</Button>
                    : "Every track is solved."}
                </Notice>
              )}
            </div>
          ) : (
            <Empty title={`${track.title} is locked`} action={<Button variant="ghost" onClick={() => open(TRACKS[firstOpen].id)}>Go to {TRACKS[firstOpen].title}</Button>}>
              Solve every task in {TRACKS[index - 1].title} to open it.
            </Empty>
          )}
        </TabPanel>
      </div>
    </article>
  );
}
