/** BIOES label scheme over the 8 PII categories. */

export const CATS = [
  "NAME", "EMAIL", "PHONE", "ADDRESS", "ID_NUMBER", "SECRET", "ONLINE_ID", "DOB",
] as const;

export type Cat = (typeof CATS)[number];

export const LABELS: string[] = ["O"];
for (const c of CATS) {
  for (const p of ["B", "I", "E", "S"]) {
    LABELS.push(`${p}-${c}`);
  }
}

export const LABEL2ID: Record<string, number> = {};
export const ID2LABEL: Record<number, string> = {};
LABELS.forEach((l, i) => {
  LABEL2ID[l] = i;
  ID2LABEL[i] = l;
});

export const NUM_LABELS = LABELS.length;
