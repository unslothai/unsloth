// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { WallExample } from "@/features/create";

import afterglow from "./afterglow.webp";
import cat from "./cat.webp";
import cloud from "./cloud.webp";
import crispy from "./crispy.webp";
import hello from "./hello.webp";
import koi from "./koi.webp";
import leap from "./leap.webp";
import market from "./market.webp";
import matcha from "./matcha.webp";
import paper from "./paper.webp";
import perfume from "./perfume.webp";
import profile from "./profile.webp";
import ramen from "./ramen.webp";
import sloth from "./sloth.webp";
import slowSunday from "./slow-sunday.webp";
import station from "./station.webp";

/** What an empty gallery shows: pictures made with Gemini, and the words that ask for them. */
export const IMAGE_EXAMPLES: readonly WallExample[] = [
  {
    src: hello,
    size: [1152, 864],
    prompt:
      'Bold condensed typography poster, the words "Hello again" in huge crinkled holographic foil letters with rainbow reflections, on glossy deep red paper',
  },
  {
    src: sloth,
    size: [864, 1152],
    prompt:
      "Children's book illustration in wax crayon and colored pencil, a happy sloth in a yellow raincoat riding a red bicycle through puddles, a small duck following",
  },
  {
    src: cloud,
    size: [1360, 768],
    prompt:
      "Surreal photograph of a fluffy white cloud floating inside an empty pastel pink room, a small yellow armchair beneath it, tall arched window, long soft shadows",
  },
  {
    src: cat,
    size: [864, 1152],
    prompt:
      "Portrait photograph of a sleek black cat with bright amber eyes in front of a deep emerald velvet curtain, soft window light, shallow depth of field",
  },
  {
    src: station,
    size: [1360, 768],
    prompt:
      "Hand-painted anime background of a small seaside train station in summer, a yellow train arriving, huge white clouds, turquoise sea, wildflowers by the track",
  },
  {
    src: profile,
    size: [1024, 1024],
    prompt:
      "Flat gouache painting of a woman in side profile with a long braided ponytail, big orange earring and a cobalt blue coat, dusty pink background, dry brush texture",
  },
  {
    src: afterglow,
    size: [1024, 1024],
    prompt:
      'Flowing chrome script lettering that says "Afterglow", sharp liquid metal swashes, violet reflections, on pure black, Y2K logo style',
  },
  {
    src: leap,
    size: [864, 1152],
    prompt:
      "Street fashion photo from a very low angle, a dancer mid-jump in oversized orange trousers and a cobalt jacket, purple sneakers close to the lens, clear blue sky",
  },
  {
    src: slowSunday,
    size: [864, 1152],
    prompt:
      'Two-color risograph poster in orange and teal, a giant citrus slice as the sun over calm waves, grainy halftone, the title "SLOW SUNDAY" in chunky letters',
  },
  {
    src: market,
    size: [1360, 768],
    prompt:
      "16-bit pixel art of a rainy night market street, neon signs reflected in puddles, food stalls with steam, one person with a red umbrella, purple and teal palette",
  },
  {
    src: koi,
    size: [1024, 1024],
    prompt:
      "Close-up of thick hand embroidery on navy linen, two koi fish circling among lotus leaves, glossy satin stitches in vermilion, gold and white",
  },
  {
    src: crispy,
    size: [864, 1152],
    prompt:
      'The word "CRISPY" built from toasted bread letters with melting butter, on a pale stone table against a sky blue wall, crumbs around, studio food photography',
  },
  {
    src: paper,
    size: [1360, 768],
    prompt:
      "Layered paper-cut landscape, misty mountains, pine forest and a river in deep greens and coral, a small red cabin, real paper texture with soft shadows",
  },
  {
    src: ramen,
    size: [1024, 1024],
    prompt:
      "Isometric 3D clay miniature of a tiny ramen shop at night, glowing paper lanterns, steam rising, little stools and plants, soft studio light, cream background",
  },
  {
    src: matcha,
    size: [864, 1152],
    prompt:
      'Clean illustrated infographic titled "HOW TO MAKE MATCHA" with four steps, 1 Sift, 2 Pour, 3 Whisk, 4 Sip, cream background, sage green flat illustrations',
  },
  {
    src: perfume,
    size: [1152, 864],
    prompt:
      "Product photo of an amber glass perfume bottle on wet black stone, golden light through the glass, an orange slice beside it, dramatic side light",
  },
];
