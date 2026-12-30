// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { WallExample } from "@/features/create";

import afterglow from "./afterglow.webp";
import balloon from "./balloon.webp";
import cake from "./cake.webp";
import cakeChocolate from "./cake-chocolate.webp";
import cakeLemon from "./cake-lemon.webp";
import cakeStrawberry from "./cake-strawberry.webp";
import cat from "./cat.webp";
import cloud from "./cloud.webp";
import flamingos from "./flamingos.webp";
import float from "./float.webp";
import fox from "./fox.webp";
import foxHat from "./fox-hat.webp";
import foxWatercolor from "./fox-watercolor.webp";
import frog from "./frog.webp";
import poppy from "./poppy.webp";
import turtle from "./turtle.webp";
import watermelon from "./watermelon.webp";

export const IMAGE_EXAMPLES: readonly WallExample[] = [
  {
    id: "poppy",
    name: "Poppy against the sky",
    src: poppy,
    size: [960, 1152],
    bytes: 49_814,
    prompt:
      "Realistic photograph of a single wild orange poppy in tall grass against a deep blue sky, seen from low on the ground, sunlight on the crinkled petals",
    style:
      "realistic nature photograph from a low angle, late sunlight, deep blue sky, crisp detail",
  },
  {
    id: "cat",
    name: "Cat on a rainy day",
    src: cat,
    size: [864, 1152],
    bytes: 45_852,
    prompt:
      "Realistic photograph of a black cat resting on a stack of old books beside a rainy window, eyes half open, soft gray daylight, raindrops on the glass",
    style:
      "realistic photograph, soft gray window light, muted colors, quiet rainy mood, shallow depth of field",
  },
  {
    id: "float",
    name: "Pool letters",
    src: float,
    size: [1152, 864],
    bytes: 102_552,
    prompt:
      'Aerial photograph straight down on a turquoise swimming pool: big glossy inflatable letters spell the word "FLOAT" on the water in coral, yellow, white and pink, bright noon sun, rippling caustic light, crisp shadows on the pool floor, pale stone edge, playful editorial photo',
    style:
      "aerial photograph straight down, bright noon sun, turquoise water, crisp shadows, playful editorial photo",
  },
  {
    id: "fox",
    name: "Fox in the forest",
    src: fox,
    size: [1024, 1024],
    bytes: 145_154,
    prompt:
      "Realistic wildlife photograph of a red fox sitting on a forest path, bushy tail curled around its feet, looking at the camera, soft green light through tall trees, telephoto lens, blurred background",
    style:
      "realistic wildlife photograph, soft green light through tall trees, telephoto lens, blurred background, natural colors",
    versions: [
      {
        src: foxHat,
        change: "Move closer and add a red knitted hat",
        prompt:
          "Realistic wildlife portrait of a red fox in a green forest, head tilted to one side, wearing a chunky hand-knitted red wool hat with a pom-pom, its ears poking out through the knit, looking at the camera, soft morning light, telephoto lens, blurred background",
      },
      {
        src: foxWatercolor,
        change: "Paint it in watercolor",
        prompt:
          "Loose watercolor painting of a red fox sitting on a forest path, bushy tail curled around its feet, looking at the viewer, soft green washes for the trees, textured white paper with visible grain",
      },
    ],
  },
  {
    id: "cloud",
    name: "Cloud in a room",
    src: cloud,
    size: [1152, 864],
    bytes: 30_864,
    prompt:
      "Surreal photograph of a fluffy white cloud floating inside an empty pastel pink room, a small yellow armchair beneath it, tall arched window, long soft shadows",
    style:
      "surreal photograph in an empty pastel pink room, tall arched window, long soft shadows, minimal and dreamy",
  },
  {
    id: "balloon",
    name: "Balloon at sunrise",
    src: balloon,
    size: [960, 1040],
    bytes: 36_700,
    prompt:
      "Realistic photograph of a single hot air balloon with warm red and cream stripes floating low over misty green fields at sunrise, soft pink and gold sky, lots of open sky",
    style:
      "realistic photograph at sunrise, thin mist, soft pink and gold sky, lots of open space, calm and minimal",
  },
  {
    id: "cake",
    name: "Pistachio and rose cake",
    src: cake,
    size: [896, 1120],
    bytes: 94_964,
    prompt:
      "Editorial food photography in a bright, sun-drenched pastel kitchen, shot from a 45-degree high three-quarter angle. At the center sits a two-layer golden sponge cake. Thick, glossy white glaze drips generously down the sides of both naked cake layers, and the top is scattered with crushed green pistachios and dried magenta rose petals. The cake rests on a glossy pale pistachio-green milk-glass pedestal stand set on a white marble countertop with soft gray veining. Behind the counter is a backsplash of glossy, slightly uneven handmade pastel pink square ceramic tiles with white grout. Arranged casually around the centerpiece: a square vintage translucent pink depression glass plate in the left-center foreground holding a slice of the two-layer cake resting on its side; a smaller matching glazed cake on a vintage silver pedestal stand partially cropped on the right; a small round white floral porcelain plate with a slice of cake softly out of focus in the bottom right; a white scalloped plate with a slice on the far left; and a vintage silver fork resting on a folded white-and-sage-green striped linen napkin in the bottom left corner. Warm, direct natural sunlight enters from the upper left, casting soft yet defined directional shadows to the right across the pink tiles and marble. Warm rosy-golden color grading, shallow depth of field with crisp focus on the main cake, rich sponge and glaze textures, high-end commercial food styling photography.",
    style:
      "editorial food photograph, sun-drenched pastel kitchen, pink tiles, white marble, vintage plates, warm sunlight, soft shadows",
    versions: [
      {
        src: cakeChocolate,
        change: "Make it chocolate, with cherries",
        prompt:
          "Editorial food photography in a bright, sun-drenched pastel kitchen, shot from a 45-degree high three-quarter angle. At the center sits a two-layer dark chocolate sponge cake. Glossy dark chocolate glaze drips generously down the sides of both naked cake layers, and the top is piled with fresh red cherries and chocolate curls. The cake rests on a glossy pale pistachio-green milk-glass pedestal stand set on a white marble countertop with soft gray veining. Behind the counter is a backsplash of glossy, slightly uneven handmade pastel pink square ceramic tiles with white grout. Arranged casually around the centerpiece: a square vintage translucent pink depression glass plate in the left-center foreground holding a slice of the two-layer cake resting on its side; a smaller matching glazed cake on a vintage silver pedestal stand partially cropped on the right; a small round white floral porcelain plate with a slice of cake softly out of focus in the bottom right; a white scalloped plate with a slice on the far left; and a vintage silver fork resting on a folded white-and-sage-green striped linen napkin in the bottom left corner. Warm, direct natural sunlight enters from the upper left, casting soft yet defined directional shadows to the right across the pink tiles and marble. Warm rosy-golden color grading, shallow depth of field with crisp focus on the main cake, rich sponge and glaze textures, high-end commercial food styling photography.",
      },
      {
        src: cakeLemon,
        change: "Make it lemon, with blueberries",
        prompt:
          "Editorial food photography in a bright, sun-drenched pastel kitchen, shot from a 45-degree high three-quarter angle. At the center sits a two-layer lemon sponge cake. Glossy pale yellow lemon glaze drips generously down the sides of both naked cake layers, and the top is scattered with fresh blueberries, thin lemon slices and small white flowers. The cake rests on a glossy pale pistachio-green milk-glass pedestal stand set on a white marble countertop with soft gray veining. Behind the counter is a backsplash of glossy, slightly uneven handmade pastel pink square ceramic tiles with white grout. Arranged casually around the centerpiece: a square vintage translucent pink depression glass plate in the left-center foreground holding a slice of the two-layer cake resting on its side; a smaller matching glazed cake on a vintage silver pedestal stand partially cropped on the right; a small round white floral porcelain plate with a slice of cake softly out of focus in the bottom right; a white scalloped plate with a slice on the far left; and a vintage silver fork resting on a folded white-and-sage-green striped linen napkin in the bottom left corner. Warm, direct natural sunlight enters from the upper left, casting soft yet defined directional shadows to the right across the pink tiles and marble. Warm rosy-golden color grading, shallow depth of field with crisp focus on the main cake, rich sponge and glaze textures, high-end commercial food styling photography.",
      },
      {
        src: cakeStrawberry,
        change: "Make it a strawberry shortcake",
        prompt:
          "Editorial food photography in a bright, sun-drenched pastel kitchen, shot from a 45-degree high three-quarter angle. At the center sits a two-layer strawberry shortcake. Light vanilla sponge layers hold a thick layer of white custard cream and sliced fresh strawberries, with more white custard cream spread on top under whole and halved strawberries. The cake rests on a glossy pale pistachio-green milk-glass pedestal stand set on a white marble countertop with soft gray veining. Behind the counter is a backsplash of glossy, slightly uneven handmade pastel pink square ceramic tiles with white grout. Arranged casually around the centerpiece: a square vintage translucent pink depression glass plate in the left-center foreground holding a slice of the two-layer cake resting on its side; a smaller matching cake on a vintage silver pedestal stand partially cropped on the right; a small round white floral porcelain plate with a slice of cake softly out of focus in the bottom right; a white scalloped plate with a slice on the far left; and a vintage silver fork resting on a folded white-and-sage-green striped linen napkin in the bottom left corner. Warm, direct natural sunlight enters from the upper left, casting soft yet defined directional shadows to the right across the pink tiles and marble. Warm rosy-golden color grading, shallow depth of field with crisp focus on the main cake, rich sponge and cream textures, high-end commercial food styling photography.",
      },
    ],
  },
  {
    id: "turtle",
    name: "Sea turtle",
    src: turtle,
    size: [1152, 864],
    bytes: 103_928,
    prompt:
      "Realistic underwater photograph of a sea turtle gliding over a coral reef, beams of sunlight from the surface, clear blue water, small fish in the distance",
    style:
      "realistic underwater photograph, beams of sunlight from the surface, clear blue water",
  },
  {
    id: "watermelon",
    name: "Watermelon slope",
    src: watermelon,
    size: [864, 1152],
    bytes: 131_850,
    prompt:
      "Risograph print of an enormous slice of watermelon used as a ski slope, tiny skiers in colorful suits gliding down the red flesh between giant black seeds, a small chairlift climbing the green rind, overprinted hot pink, green and navy inks, visible halftone grain, slight misregistration, flat butter yellow sky, bold shapes, summery and surreal",
    style:
      "risograph print, overprinted hot pink, green and navy inks, visible halftone grain, slight misregistration, flat color sky, bold shapes",
  },
  {
    id: "frog",
    name: "Frog chef",
    src: frog,
    size: [1152, 864],
    bytes: 84_998,
    prompt:
      "Handmade claymation film still: a small green frog chef in a tall white hat flipping a pancake in a cozy kitchen inside a mushroom, tiny copper pans, visible fingerprints in the clay, warm lamplight, miniature set, shallow depth of field, delightful and funny",
    style:
      "handmade claymation film still, visible fingerprints in the clay, warm lamplight, miniature set, shallow depth of field",
  },
  {
    id: "flamingos",
    name: "Flamingos from above",
    src: flamingos,
    size: [1152, 864],
    bytes: 152_790,
    prompt:
      "Aerial drone photograph of a flock of flamingos flying over a shallow lake with swirling natural patterns of rose, rust, white and teal, long shadows on the water, straight down view, abstract and graphic, crisp early morning light, award winning nature photography",
    style:
      "aerial drone photograph, straight down view, swirling natural patterns, abstract and graphic, crisp early morning light",
  },
  {
    id: "afterglow",
    name: "Chrome lettering",
    src: afterglow,
    size: [1152, 864],
    bytes: 45_998,
    prompt:
      'Flowing chrome script lettering that says "Afterglow", sharp liquid metal swashes, violet reflections, on pure black, Y2K logo style',
    style:
      "liquid chrome script lettering, sharp swashes, violet reflections, pure black background, Y2K logo style",
  },
];
