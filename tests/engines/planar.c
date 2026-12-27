/* Boxes with rounded edges in a vertical plane, a floor, and one round stick with a given motion: rigid bodies, hard
   contacts, Coulomb friction, Newton's restitution. Moreau's time stepping: every step finds, by Gauss-Seidel, the
   impulses after which no contact approaches faster than its gap allows. See planar.py. */
#include <math.h>
#include <string.h>

#define BODIES 16
#define CONTACTS 512
#define FLOOR -1
#define STICK -2

static const double GRAVITY = 9.81;
static const double NEAR = 3e-4;    /* m: gaps below this are contacts */
static const double TOUCH = 1e-7;   /* m: gaps below this count as closed */
static const double CALM = 5e-3;    /* m/s: slower approaches do not bounce */
static const double BACK = 0.05;    /* share of an overlap that goes away per step, and its largest speed in m/s */

typedef struct {
    int a, b, key;
    double nx, nz;             /* normal, towards body a */
    double rax, raz, rbx, rbz; /* contact point, seen from the two bodies */
    double gap, friction, restitution;
    double goal, pn, pt, mn, mt; /* wanted normal speed; impulses; what an impulse of 1 changes */
} Contact;

/* Speed of body a relative to body b at the contact: along the normal and along the surface. */
static void speed(const Contact *c, const double *v, double stick, double *normal, double *along) {
    const double *a = v + 3 * c->a;
    double x = a[0] + a[2] * c->raz, z = a[1] - a[2] * c->rax;
    if (c->b >= 0) {
        const double *b = v + 3 * c->b;
        x -= b[0] + b[2] * c->rbz;
        z -= b[1] - b[2] * c->rbx;
    } else if (c->b == STICK) {
        x -= stick;
    }
    *normal = x * c->nx + z * c->nz;
    *along = x * c->nz - z * c->nx;
}

static void push(const Contact *c, double *v, const double *mass, const double *inertia, double pn, double pt) {
    double fx = pn * c->nx + pt * c->nz, fz = pn * c->nz - pt * c->nx;
    double *a = v + 3 * c->a;
    a[0] += fx / mass[c->a];
    a[1] += fz / mass[c->a];
    a[2] += (c->raz * fx - c->rax * fz) / inertia[c->a];
    if (c->b >= 0) {
        double *b = v + 3 * c->b;
        b[0] -= fx / mass[c->b];
        b[1] -= fz / mass[c->b];
        b[2] -= (c->rbz * fx - c->rbx * fz) / inertia[c->b];
    }
}

/* The four centres of a box's rounded corners. A state is x, z, lean; half: half sizes of the box of these centres. */
static void corners(const double *q, const double *half, double out[4][2]) {
    static const int side[4] = {1, -1, -1, 1}, end[4] = {-1, -1, 1, 1};
    double s = sin(q[2]), c = cos(q[2]);
    for (int i = 0; i < 4; i++) {
        double u = side[i] * half[0], w = end[i] * half[1];
        out[i][0] = q[0] + u * c + w * s;
        out[i][1] = q[1] - u * s + w * c;
    }
}

/* The point of that box closest to p, and its distance. */
static double closest(const double *q, const double *half, const double *p, double *out) {
    double s = sin(q[2]), c = cos(q[2]), x = p[0] - q[0], z = p[1] - q[1];
    double u = fmin(fmax(x * c - z * s, -half[0]), half[0]), w = fmin(fmax(x * s + z * c, -half[1]), half[1]);
    out[0] = q[0] + u * c + w * s;
    out[1] = q[1] - u * s + w * c;
    return hypot(p[0] - out[0], p[1] - out[1]);
}

/* n equal boxes; q and v: n times x, z, lean and their speeds. pairs: friction and restitution of a box with the floor, a
   box, the stick. stick: x and z at the start, speed, radius. Writes the state every `every` steps into out. */
int planar(int n, double *q, double *v, const double *half, double radius, double mass_, double inertia_,
           const double *pairs, const double *stick, double dt, int sweeps, int steps, int every, double *out) {
    static double warm[BODIES * (BODIES + 2) * 4][2];
    static Contact all[CONTACTS];
    double mass[BODIES], inertia[BODIES];
    if (n > BODIES) return -1;
    for (int i = 0; i < n; i++) mass[i] = mass_, inertia[i] = inertia_;
    memset(warm, 0, sizeof warm);
    for (int k = 0;; k++) {
        if (k % every == 0) memcpy(out + k / every * 3 * n, q, 3 * n * sizeof *q);
        if (k == steps) return 0;
        const double at[2] = {stick[0] + stick[2] * k * dt, stick[1]};
        double corner[BODIES][4][2];
        int count = 0;
        for (int i = 0; i < n; i++) corners(q + 3 * i, half, corner[i]);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < 4; j++) {
                for (int o = FLOOR; o < n; o++) {
                    if (o == i) continue;
                    int key = (i * (BODIES + 2) + o + 2) * 4 + j, kind = o == FLOOR ? 0 : 1;
                    double p[2] = {corner[i][j][0], 0}, apart = corner[i][j][1], reach = radius;
                    if (o != FLOOR) apart = closest(q + 3 * o, half, corner[i][j], p), reach = 2 * radius;
                    if (apart >= reach + NEAR || apart < 1e-12) {
                        warm[key][0] = warm[key][1] = 0;
                        continue;
                    }
                    Contact *c = &all[count++];
                    *c = (Contact){.a = i, .b = o, .key = key, .gap = apart - reach};
                    c->nx = (corner[i][j][0] - p[0]) / apart, c->nz = (corner[i][j][1] - p[1]) / apart;
                    c->friction = pairs[2 * kind], c->restitution = pairs[2 * kind + 1];
                    double x = corner[i][j][0] - c->nx * radius, z = corner[i][j][1] - c->nz * radius;
                    if (o != FLOOR) {
                        x = p[0] + c->nx * radius, z = p[1] + c->nz * radius;
                        c->rbx = x - q[3 * o], c->rbz = z - q[3 * o + 1];
                    }
                    c->rax = x - q[3 * i], c->raz = z - q[3 * i + 1];
                }
            }
            int key = (i * (BODIES + 2) + STICK + 2) * 4;
            double p[2], apart = closest(q + 3 * i, half, at, p), reach = radius + stick[3];
            if (apart < reach + NEAR && apart > 1e-12) {
                Contact *c = &all[count++];
                *c = (Contact){.a = i, .b = STICK, .key = key, .gap = apart - reach};
                c->nx = (p[0] - at[0]) / apart, c->nz = (p[1] - at[1]) / apart;
                c->friction = pairs[4], c->restitution = pairs[5];
                c->rax = at[0] + c->nx * stick[3] - q[3 * i], c->raz = at[1] + c->nz * stick[3] - q[3 * i + 1];
            } else {
                warm[key][0] = warm[key][1] = 0;
            }
            if (count > CONTACTS - 100) return -1;
        }
        double before[3 * BODIES];
        memcpy(before, v, 3 * n * sizeof *v);
        for (int i = 0; i < n; i++) v[3 * i + 1] -= GRAVITY * dt;
        for (int i = 0; i < count; i++) {
            Contact *c = &all[i];
            double an = c->raz * c->nx - c->rax * c->nz, at_ = c->raz * c->nz + c->rax * c->nx, un, ut;
            c->mn = 1 / mass[c->a] + an * an / inertia[c->a], c->mt = 1 / mass[c->a] + at_ * at_ / inertia[c->a];
            if (c->b >= 0) {
                an = c->rbz * c->nx - c->rbx * c->nz, at_ = c->rbz * c->nz + c->rbx * c->nx;
                c->mn += 1 / mass[c->b] + an * an / inertia[c->b], c->mt += 1 / mass[c->b] + at_ * at_ / inertia[c->b];
            }
            speed(c, before, stick[2], &un, &ut);
            c->goal = c->gap > 0 ? -c->gap / dt : fmin(BACK * fmax(-c->gap - TOUCH, 0) / dt, BACK);
            /* The bounce belongs to the step in which the surfaces meet, and to the speed before it. */
            if (c->gap + un * dt <= TOUCH && un < -CALM && c->restitution > 0)
                c->goal = fmax(c->goal, -c->restitution * un);
            c->pn = warm[c->key][0], c->pt = warm[c->key][1];
            push(c, v, mass, inertia, c->pn, c->pt);
        }
        double change = 1;
        for (int sweep = 0; sweep < sweeps && change > 1e-13; sweep++) {
            change = 0;
            for (int i = 0; i < count; i++) {
                Contact *c = &all[i];
                double un, ut;
                speed(c, v, stick[2], &un, &ut);
                double pn = fmax(c->pn + (c->goal - un) / c->mn, 0), d = pn - c->pn;
                push(c, v, mass, inertia, d, 0);
                c->pn = pn, change = fmax(change, fabs(d));
                speed(c, v, stick[2], &un, &ut);
                double most = c->friction * c->pn, pt = fmin(fmax(c->pt - ut / c->mt, -most), most);
                d = pt - c->pt;
                push(c, v, mass, inertia, 0, d);
                c->pt = pt, change = fmax(change, fabs(d));
            }
        }
        for (int i = 0; i < count; i++) warm[all[i].key][0] = all[i].pn, warm[all[i].key][1] = all[i].pt;
        for (int i = 0; i < 3 * n; i++) q[i] += dt * v[i];
    }
}
