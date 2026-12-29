/** Requests in progress on average (Little's law: arrival rate × time each takes). */
export function offeredLoad(users: number, requestsPerMinute: number, seconds: number): number {
  return (users * requestsPerMinute * seconds) / 60;
}

/** Erlang C: probability that an arriving request waits, with `slots` slots and load `load`. */
export function waitProbability(load: number, slots: number): number {
  if (load >= slots) return 1;
  // One over the chance that all slots are busy, as a sum that is cut off once the rest cannot be seen:
  // a small model has a million slots, and this runs on every change in the page.
  let sum = 1;
  let term = 1;
  for (let k = slots; k > 0 && sum < 1e15 && term > sum * 1e-16; k--) sum += term *= k / load;
  const blocking = 1 / sum;
  return (slots * blocking) / (slots - load * (1 - blocking));
}

/** Fewest slots for which at most `maxWait` of the requests of `users` active users wait. */
export function slotsForUsers(users: number, requestsPerMinute: number, seconds: number, maxWait = 0.01): number {
  // A user cannot send requests faster than one is answered.
  const load = users * Math.min(1, (requestsPerMinute * seconds) / 60);
  let low = 1;
  let high = Math.ceil(load * 2) + 50;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (waitProbability(load, middle) <= maxWait) high = middle;
    else low = middle + 1;
  }
  return low;
}

/**
 * Most active users for whom at most `maxWait` of requests wait. Assumes independent users,
 * Poisson arrivals at a steady rate and exponential request times.
 */
export function maxActiveUsers(slots: number, requestsPerMinute: number, seconds: number, maxWait = 0.01): number {
  if (slots < 1) return 0;
  // A user cannot send requests faster than one is answered.
  const perUser = Math.min(1, (requestsPerMinute * seconds) / 60);
  let low = 0;
  let high = Math.ceil(slots / perUser);
  while (low < high) {
    const middle = Math.ceil((low + high) / 2);
    if (waitProbability(middle * perUser, slots) <= maxWait) low = middle;
    else high = middle - 1;
  }
  return low;
}
