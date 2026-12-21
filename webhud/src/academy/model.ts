// The academy's tasks and how an answer is graded. Keys live in tasks.json, which
// tests/test_academy_tasks.py runs, so change a task there.
import raw from "./tasks.json";

interface TaskBase {
  id: string;
  track: string;
  title: string;
  prompt: string;
  hint: string;
  explain: string;
}

export interface ChoiceTask extends TaskBase { type: "choice"; code?: string; options: string[]; answer: number }
export interface OrderTask extends TaskBase { type: "order"; given?: string; lines: string[]; start: number[]; alsoAccept?: number[][] }
export interface FillTask extends TaskBase { type: "fill"; code: string; answers: string[] }
export type Task = ChoiceTask | OrderTask | FillTask;

export interface Track { id: string; title: string; idea: string }

const DATA = raw as unknown as { tracks: Track[]; tasks: Task[] };

export const TRACKS = DATA.tracks;
export const TASKS = DATA.tasks;

export const tasksIn = (trackId: string): Task[] => TASKS.filter((t) => t.track === trackId);

export const canonicalOrder = (task: OrderTask): number[] => task.lines.map((_, i) => i);

export function orderIsCorrect(task: OrderTask, order: number[]): boolean {
  const text = (o: number[]) => o.map((i) => task.lines[i]).join("\n");
  return [canonicalOrder(task), ...(task.alsoAccept ?? [])].some((accepted) => text(accepted) === text(order));
}

// "- q" and "-q" are the same answer; Python is case sensitive, so case is kept.
const normalise = (s: string) => s.trim().replace(/\s+/g, " ").replace(/ ?([^\w\s]) ?/g, "$1");

export const fillIsCorrect = (task: FillTask, reply: string): boolean => task.answers.some((a) => normalise(a) === normalise(reply));
