// Keeps the picture going on a weak computer: when pictures come too slowly they get coarser, and as soon as everything stands still
// one more is drawn as sharp as the screen allows.

const SLOW_MS = 40;
const LEARN = 0.25; // weight of the last picture in the mean
const FIRST = 4; // so many pictures are waited for before anything is decided
const COARSER = 0.7;
const COARSEST = 0.4;

export class Pace {
  /** @param {(share: number) => void} resize makes the picture that many times as fine along each side. It is empty then until it is drawn. */
  constructor(resize) {
    this.resize = resize;
    this.share = 1; // while things move
    this.now = 1;
    this.last = 0;
    this.mean = 0;
    this.count = 0; // pictures one after the other
  }

  /** Once per turn of the browser, before the picture. @param {number} at ms @param {boolean} moves whether there will be one */
  turn(at, moves) {
    if (!moves) {
      this.count = 0;
      return this.now < 1 && this.set(1);
    }
    const took = at - this.last;
    this.last = at;
    if (++this.count === 1) return;
    this.mean = this.count === 2 ? took : this.mean + LEARN * (took - this.mean);
    if (this.count > FIRST && this.mean > SLOW_MS && this.share > COARSEST) {
      this.share = Math.max(COARSEST, this.share * COARSER);
      this.count = 1;
    }
    this.set(this.share);
  }

  /** @param {number} share */
  set(share) {
    if (share === this.now) return;
    this.now = share;
    this.fit();
  }

  /** The stage has another size, or the picture another fineness. */
  fit() {
    this.resize(this.now);
  }
}
