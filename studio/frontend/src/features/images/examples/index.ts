// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { WallExample } from "@/features/create";

import afterglow from "./afterglow.webp";
import balloon from "./balloon.webp";
import cake from "./cake.webp";
import cakeChocolate from "./cake-chocolate.webp";
import cakeLemon from "./cake-lemon.webp";
import cat from "./cat.webp";
import cloud from "./cloud.webp";
import crispy from "./crispy.webp";
import fox from "./fox.webp";
import foxHat from "./fox-hat.webp";
import foxWatercolor from "./fox-watercolor.webp";
import hello from "./hello.webp";
import poppy from "./poppy.webp";
import profile from "./profile.webp";
import station from "./station.webp";
import turtle from "./turtle.webp";
import valley from "./valley.webp";
import yacht from "./yacht.webp";
import yachtRed from "./yacht-red.webp";
import yachtSunset from "./yacht-sunset.webp";

/** What an empty gallery shows: pictures made with Gemini, mostly photographs, and the words that ask for them. */
export const IMAGE_EXAMPLES: readonly WallExample[] = [
  {
    id: "fox",
    name: "Fox in the forest",
    src: fox,
    size: [1024, 1024],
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
    size: [1360, 768],
    prompt:
      "Surreal photograph of a fluffy white cloud floating inside an empty pastel pink room, a small yellow armchair beneath it, tall arched window, long soft shadows",
    style:
      "surreal photograph in an empty pastel pink room, tall arched window, long soft shadows, minimal and dreamy",
  },
  {
    id: "poppy",
    name: "Poppy against the sky",
    src: poppy,
    size: [832, 1248],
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
    prompt:
      "Realistic photograph of a black cat resting on a stack of old books beside a rainy window, eyes half open, soft gray daylight, raindrops on the glass",
    style:
      "realistic photograph, soft gray window light, muted colors, quiet rainy mood, shallow depth of field",
  },
  {
    id: "cake",
    name: "Strawberry chiffon cake",
    src: cake,
    size: [1152, 864],
    prompt:
      "Minimalist realistic food photograph of a whole vanilla chiffon cake with one slice cut out, a thin layer of whipped cream and a few strawberries on top, on a plain white plate, off-white table and background, lots of empty space, soft diffused daylight",
    style:
      "minimalist realistic photograph, plain white plate, off-white background, lots of empty space, soft diffused daylight",
    versions: [
      {
        src: cakeChocolate,
        change: "Make it chocolate, with cherries",
        prompt:
          "Minimalist realistic food photograph of a whole dark chocolate chiffon cake with one slice cut out, glossy ganache and a few cherries on top, on a plain white plate, off-white table and background, lots of empty space, soft diffused daylight",
      },
      {
        src: cakeLemon,
        change: "Make it lemon, with blueberries",
        prompt:
          "Minimalist realistic food photograph of a whole lemon chiffon cake with one slice cut out, a thin lemon glaze, blueberries and two lemon slices on top, on a plain white plate, off-white table and background, lots of empty space, soft diffused daylight",
      },
    ],
  },
  {
    id: "balloon",
    name: "Balloon over lavender",
    src: balloon,
    size: [864, 1152],
    prompt:
      "Realistic photograph of a single hot air balloon with warm red and cream stripes floating low over a field of lavender at sunrise, thin mist, soft pink and gold sky, lots of open sky",
    style:
      "realistic photograph at sunrise, thin mist, soft pink and gold sky, lots of open space, calm and minimal",
  },
  {
    id: "afterglow",
    name: "Chrome lettering",
    src: afterglow,
    size: [1024, 1024],
    prompt:
      'Flowing chrome script lettering that says "Afterglow", sharp liquid metal swashes, violet reflections, on pure black, Y2K logo style',
    style:
      "liquid chrome script lettering, sharp swashes, violet reflections, pure black background, Y2K logo style",
  },
  {
    id: "turtle",
    name: "Sea turtle",
    src: turtle,
    size: [1360, 768],
    prompt:
      "Realistic underwater photograph of a sea turtle gliding over a coral reef, beams of sunlight from the surface, clear blue water, small fish in the distance",
    style:
      "realistic underwater photograph, beams of sunlight from the surface, clear blue water",
  },
  {
    id: "yacht",
    name: "Sailing yacht",
    src: yacht,
    size: [1360, 768],
    prompt:
      "Realistic photograph of a classic sailing yacht with white sails on a calm turquoise bay, forested cliffs behind, clear midday light, shot from the water",
    style:
      "realistic photograph shot from the water, clear midday light, turquoise sea",
    versions: [
      {
        src: yachtRed,
        change: "Make the sails bright red",
        prompt:
          "Realistic photograph of a classic sailing yacht with bright red sails on a calm turquoise bay, forested cliffs behind, clear midday light, shot from the water",
      },
      {
        src: yachtSunset,
        change: "Make it a warm sunset",
        prompt:
          "Realistic photograph of a classic sailing yacht with white sails on a calm bay at golden hour, warm orange sunset sky, forested cliffs behind, shot from the water",
      },
    ],
  },
  {
    id: "crispy",
    name: "Toast lettering",
    src: crispy,
    size: [864, 1152],
    prompt:
      'The word "CRISPY" built from toasted bread letters with melting butter, on a pale stone table against a sky blue wall, crumbs around, studio food photography',
    style:
      "letters built from toasted bread with melting butter, pale stone table, sky blue wall, studio food photography",
  },
  {
    id: "valley",
    name: "Foggy valley at sunrise",
    src: valley,
    size: [1360, 768],
    prompt:
      "Realistic landscape photograph of a pine valley filled with fog at sunrise, seen from a high ridge, layers of blue mountains, golden light catching the treetops",
    style:
      "realistic landscape photograph, golden sunrise light, layers of distance, wide view, fine detail",
  },
  {
    id: "profile",
    name: "Painted profile",
    src: profile,
    size: [1024, 1024],
    prompt:
      "Flat gouache painting of a woman in side profile with a long braided ponytail, big orange earring and a cobalt blue coat, dusty pink background, dry brush texture",
    style:
      "flat gouache painting, simple bold shapes, dusty pink background, dry brush texture",
  },
  {
    id: "station",
    name: "Seaside station",
    src: station,
    size: [1360, 768],
    prompt:
      "Hand-painted anime background of a small seaside train station in summer, a yellow train arriving, huge white clouds, turquoise sea, wildflowers by the track",
    style:
      "hand-painted anime background, huge white summer clouds, long afternoon shadows",
  },
  {
    id: "hello",
    name: "Foil lettering",
    src: hello,
    size: [1152, 864],
    prompt:
      'Bold condensed typography poster, the words "Hello again" in huge crinkled holographic foil letters with rainbow reflections, on glossy deep red paper',
    style:
      "huge crinkled holographic foil letters, rainbow reflections, glossy deep red paper, bold condensed typography poster",
  },
];
