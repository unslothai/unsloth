// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Chart rows of a growing run: points that were there before keep their rows, only new ones are made. */
export function createRowAppender<P extends object, R extends object>(
  make: (point: P) => R | null,
): (points: readonly P[]) => R[] {
  let seen: readonly P[] = [];
  let rows: R[] = [];
  return (points) => {
    let same = 0;
    while (
      same < seen.length &&
      same < points.length &&
      seen[same] === points[same]
    ) {
      same += 1;
    }
    let kept = rows.length;
    for (let index = same; index < seen.length; index += 1) {
      if (make(seen[index])) kept -= 1;
    }
    const added: R[] = [];
    for (let index = same; index < points.length; index += 1) {
      const row = make(points[index]);
      if (row) added.push(row);
    }
    if (kept < rows.length || added.length > 0) {
      rows = rows.slice(0, kept).concat(added);
    }
    seen = points;
    return rows;
  };
}

/** Steps with a value in any of the histories, in order. */
export function stepsOf(
  ...histories: readonly (readonly { step: number }[])[]
): number[] {
  const [first, ...others] = histories;
  // Most runs log every value at every step.
  if (
    first.every(
      ({ step }, index) =>
        (index === 0 || step > first[index - 1].step) &&
        others.every((other) => other[index]?.step === step),
    ) &&
    others.every((other) => other.length === first.length)
  ) {
    return first.map((point) => point.step);
  }
  const steps = new Set<number>();
  for (const history of histories) {
    for (const point of history) {
      steps.add(point.step);
    }
  }
  return Array.from(steps).sort((a, b) => a - b);
}
