import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { ArrowDown, ArrowUp } from "lucide-react";
import { Badge, Button, Notice, Panel } from "../components/ui";
import { canonicalOrder, fillIsCorrect, orderIsCorrect, type ChoiceTask, type FillTask, type OrderTask, type Task } from "./model";

type Result = "idle" | "wrong" | "right";

const KIND = { choice: "Choose", order: "Put in order", fill: "Fill in" } as const;

interface CardProps { number: number; task: Task; solved: boolean; onSolved: (id: string) => void }

function Code({ children }: { children: string }) {
  return (
    <pre className="scroll-thin overflow-x-auto rounded-md border border-line bg-surface-sunk p-3 font-mono text-xs leading-relaxed text-ink">
      <code>{children}</code>
    </pre>
  );
}

export function TaskCard({ number, task, solved, onSolved }: CardProps) {
  const [result, setResult] = useState<Result>(solved ? "right" : "idle");
  const [tried, setTried] = useState(false);
  const [shown, setShown] = useState(false);

  const check = (correct: boolean) => {
    setResult(correct ? "right" : "wrong");
    setTried(true);
    if (correct) onSolved(task.id);
  };
  const edited = () => setResult("idle");
  const answerProps = { solved, check, edited };

  return (
    <Panel title={`${number}. ${task.title}`} actions={<>
      <Badge>{KIND[task.type]}</Badge>
      {solved && <Badge tone="good">Solved</Badge>}
    </>}>
      <p className="mb-3 text-sm text-ink">{task.prompt}</p>
      {task.type === "choice" ? <Choice task={task} {...answerProps} />
        : task.type === "order" ? <Ordering task={task} {...answerProps} />
          : <Fill task={task} {...answerProps} />}
      <div className="mt-3 flex flex-col gap-2" aria-live="polite">
        {result === "right" && <Notice tone="success" title="Correct">{task.explain}</Notice>}
        {result === "wrong" && <Notice tone="warning" title="Not yet">{task.hint}</Notice>}
        {tried && !solved && !shown && <div><Button variant="quiet" onClick={() => setShown(true)}>Show solution</Button></div>}
        {shown && !solved && (
          <Notice tone="info" title="Solution">
            <Solution task={task} />
            <p className="mt-2">{task.explain}</p>
          </Notice>
        )}
      </div>
    </Panel>
  );
}

function Solution({ task }: { task: Task }) {
  if (task.type === "choice") return <p className="font-mono text-xs text-ink">{task.options[task.answer]}</p>;
  if (task.type === "fill") return <p className="font-mono text-xs text-ink">{task.answers[0]}</p>;
  return <Code>{canonicalOrder(task).map((i) => task.lines[i]).join("\n")}</Code>;
}

interface AnswerProps { solved: boolean; check: (correct: boolean) => void; edited: () => void }

function CheckRow({ disabled, onCheck, children }: { disabled: boolean; onCheck?: () => void; children: ReactNode }) {
  return <Button className="mt-3 self-start" type={onCheck ? "button" : "submit"} disabled={disabled} onClick={onCheck}>{children}</Button>;
}

function Choice({ task, solved, check, edited }: AnswerProps & { task: ChoiceTask }) {
  const [picked, setPicked] = useState<number | null>(solved ? task.answer : null);
  const name = useId();
  return (
    <div className="flex flex-col">
      {task.code && <Code>{task.code}</Code>}
      <fieldset className="mt-2">
        <legend className="sr-only">{task.prompt}</legend>
        {task.options.map((option, i) => (
          <label key={option} className="flex min-h-[44px] cursor-pointer items-center gap-3 rounded-md px-2 text-sm text-ink hover:bg-surface-raised">
            <input type="radio" name={name} className="focus-ring h-4 w-4 accent-electric" checked={picked === i}
              onChange={() => { setPicked(i); edited(); }} />
            <span className={task.code ? "font-mono text-xs" : ""}>{option}</span>
          </label>
        ))}
      </fieldset>
      <CheckRow disabled={picked === null} onCheck={() => check(picked === task.answer)}>Check answer</CheckRow>
    </div>
  );
}

function Ordering({ task, solved, check, edited }: AnswerProps & { task: OrderTask }) {
  const [order, setOrder] = useState<number[]>(solved ? canonicalOrder(task) : task.start);
  const [moved, setMoved] = useState<{ line: number; by: -1 | 1 } | null>(null);
  const buttons = useRef(new Map<string, HTMLButtonElement | null>());

  // Reordering moves the focused button in the DOM, so put focus back on the line that moved.
  useEffect(() => {
    if (!moved) return;
    const same = buttons.current.get(`${moved.line}:${moved.by}`);
    (same?.disabled ? buttons.current.get(`${moved.line}:${-moved.by}`) : same)?.focus();
  }, [moved, order]);

  const move = (at: number, by: -1 | 1) => {
    const next = [...order];
    [next[at], next[at + by]] = [next[at + by], next[at]];
    setOrder(next);
    setMoved({ line: order[at], by });
    edited();
  };

  return (
    <div className="flex flex-col">
      {task.given && <><p className="meta mb-1">Already in place:</p><Code>{task.given}</Code></>}
      <ol className="mt-2 flex flex-col gap-1">
        {order.map((line, at) => (
          <li key={line} className="flex items-center gap-1 rounded-md border border-line bg-surface-sunk pl-3">
            <code className="min-w-0 flex-1 whitespace-pre-wrap break-words py-2 font-mono text-xs text-ink">{task.lines[line]}</code>
            {([-1, 1] as const).map((by) => (
              <button key={by} type="button" ref={(el) => { buttons.current.set(`${line}:${by}`, el); }}
                className="focus-ring inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-md text-ink-muted hover:bg-surface-raised hover:text-ink disabled:opacity-30"
                disabled={by === -1 ? at === 0 : at === order.length - 1} onClick={() => move(at, by)}
                aria-label={`Move line ${at + 1} ${by === -1 ? "up" : "down"}: ${task.lines[line].trim()}`}>
                {by === -1 ? <ArrowUp className="h-4 w-4" aria-hidden /> : <ArrowDown className="h-4 w-4" aria-hidden />}
              </button>
            ))}
          </li>
        ))}
      </ol>
      <CheckRow disabled={false} onCheck={() => check(orderIsCorrect(task, order))}>Check order</CheckRow>
    </div>
  );
}

function Fill({ task, solved, check, edited }: AnswerProps & { task: FillTask }) {
  const [reply, setReply] = useState(solved ? task.answers[0] : "");
  const id = useId();
  return (
    <form className="flex flex-col" onSubmit={(e) => { e.preventDefault(); if (reply.trim()) check(fillIsCorrect(task, reply)); }}>
      <Code>{task.code}</Code>
      <label htmlFor={id} className="mb-1.5 mt-3 text-sm font-medium text-ink">What goes in the blank?</label>
      <input id={id} className="field max-w-xs font-mono" value={reply} autoComplete="off" autoCapitalize="none" autoCorrect="off" spellCheck={false}
        onChange={(e) => { setReply(e.target.value); edited(); }} />
      <CheckRow disabled={!reply.trim()}>Check answer</CheckRow>
    </form>
  );
}
