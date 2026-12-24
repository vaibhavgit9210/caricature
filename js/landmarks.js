// MediaPipe Face Landmarker indices, by feature. Image-left first ("right" eye in MediaPipe's words).
import { lerp } from './shapes.js';

export const OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
  377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
// Ear to ear under the chin.
export const JAW = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454];
// Eyes: lids, corners outer -> inner; the fold above the lid and the bag below it.
export const EYES = [
  { up: [33, 246, 161, 160, 159, 158, 157, 173, 133], lo: [33, 7, 163, 144, 145, 153, 154, 155, 133], iris: 468,
    fold: [130, 247, 30, 29, 27, 28, 56, 190, 243], bag: [226, 31, 228, 229, 230, 231, 232, 233, 244] },
  { up: [263, 466, 388, 387, 386, 385, 384, 398, 362], lo: [263, 249, 390, 373, 374, 380, 381, 382, 362], iris: 473,
    fold: [359, 467, 260, 259, 257, 258, 286, 414, 463], bag: [446, 261, 448, 449, 450, 451, 452, 453, 464] },
];
// Brows outer -> inner: upper edge, lower edge.
export const BROWS = [[[70, 63, 105, 66, 107], [46, 53, 52, 65, 55]], [[300, 293, 334, 296, 336], [276, 283, 282, 295, 285]]];
export const LIP_UP = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291], LIP_LO = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291];
export const IN_UP = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308], IN_LO = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308];
// Lines a face can have, each on both sides.
export const FOLDS = {
  smile: [[129, 203, 206, 216, 212], [358, 423, 426, 436, 432]],         // nose to mouth corner
  corner: [[61, 204, 211], [291, 424, 431]],                             // mouth corner to jaw
  bag: [[31, 228, 229, 230, 231, 232, 233], [261, 448, 449, 450, 451, 452, 453]],
};
const BROW_ROW = [105, 66, 107, 9, 336, 296, 334], TOP_ROW = [103, 67, 109, 10, 338, 297, 332];
export const foreheadRow = (P, t) => BROW_ROW.map((l, i) => lerp(P[l], P[TOP_ROW[i]], t));
