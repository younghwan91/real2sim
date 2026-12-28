// Keeps the picture going on a weak computer: when pictures come too slowly they get coarser, and as soon as everything stands still
// one more is drawn as sharp as the screen allows.

const SLOW_MS = 40;
const LEARN = 0.25; // weight of the last picture in the mean
const FIRST = 4; // so many pictures are waited for before anything is decided
const COARSER = 0.7;
const COARSEST = 0.4;

export class Pace {
  /** @param {(share: number) => void} resize draws with that share of the pixels along each side from now on */
  constructor(resize) {
    this.resize = resize;
    this.share = 1; // while things move
    this.sharp = true;
    this.last = 0;
    this.mean = 0;
    this.count = 0;
  }

  /** The stage has another size. */
  fit() {
    this.resize(this.sharp ? 1 : this.share);
  }

  /** Once per turn of the browser. @param {number} at ms @param {boolean} drawn whether there was a picture */
  drew(at, drawn) {
    if (!drawn) {
      if (this.count && !this.sharp) {
        this.sharp = true;
        this.fit();
      }
      this.count = 0;
      return;
    }
    const took = at - this.last;
    this.last = at;
    this.count++;
    if (this.count === 1) return;
    this.mean = this.count === 2 ? took : this.mean + LEARN * (took - this.mean);
    if (this.sharp && this.share < 1 && this.count === 2) {
      this.sharp = false;
      this.fit();
    } else if (this.count > FIRST && this.mean > SLOW_MS && this.share > COARSEST) {
      this.share = Math.max(COARSEST, this.share * COARSER);
      this.sharp = false;
      this.count = 1;
      this.fit();
    }
  }
}
