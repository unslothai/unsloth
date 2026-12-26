// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { WallExample } from "@/features/create";

import afterglow from "./afterglow.webp";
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
import house from "./house.webp";
import leap from "./leap.webp";
import perfume from "./perfume.webp";
import poppy from "./poppy.webp";
import profile from "./profile.webp";
import station from "./station.webp";
import turtle from "./turtle.webp";
import valley from "./valley.webp";
import waterfall from "./waterfall.webp";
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
        change: "Give it a red knitted hat",
        prompt:
          "Realistic wildlife photograph of a red fox sitting on a forest path, wearing a small red knitted beanie between its ears, bushy tail curled around its feet, looking at the camera, soft green light through tall trees, telephoto lens, blurred background",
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
    id: "hello",
    name: "Foil lettering",
    src: hello,
    size: [1152, 864],
    prompt:
      'Bold condensed typography poster, the words "Hello again" in huge crinkled holographic foil letters with rainbow reflections, on glossy deep red paper',
    style:
      "huge crinkled holographic foil letters, rainbow reflections, glossy deep red paper, bold condensed typography poster",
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
    id: "leap",
    name: "Leap in the city",
    src: leap,
    size: [864, 1152],
    prompt:
      "Street fashion photo from a very low angle, a dancer mid-jump in oversized orange trousers and a cobalt jacket, purple sneakers close to the lens, clear blue sky",
    style:
      "street fashion photo from a very low angle, wide lens, bold colors, crisp midday sun, clear blue sky",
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
    id: "house",
    name: "House by the lake",
    src: house,
    size: [1152, 864],
    prompt:
      "Realistic architecture photograph of a low modern timber and glass house beside a still lake at blue hour, warm lights inside, pine trees reflected in the water",
    style:
      "realistic architecture photograph at blue hour, warm lights inside, still reflections",
  },
  {
    id: "waterfall",
    name: "Waterfall and hiker",
    src: waterfall,
    size: [864, 1152],
    prompt:
      "Realistic photograph of a tall waterfall falling into a mossy green gorge, thin mist, one tiny hiker in a yellow jacket for scale, overcast light, long exposure",
    style:
      "realistic nature photograph, thin mist, overcast light, long exposure, one tiny figure for scale",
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
    id: "perfume",
    name: "Perfume bottle",
    src: perfume,
    size: [1152, 864],
    prompt:
      "Product photo of an amber glass perfume bottle on wet black stone, golden light through the glass, an orange slice beside it, dramatic side light",
    style:
      "product photo on wet black stone, golden light, dramatic side light, macro detail",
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
    id: "afterglow",
    name: "Chrome lettering",
    src: afterglow,
    size: [1024, 1024],
    prompt:
      'Flowing chrome script lettering that says "Afterglow", sharp liquid metal swashes, violet reflections, on pure black, Y2K logo style',
    style:
      "liquid chrome script lettering, sharp swashes, violet reflections, pure black background, Y2K logo style",
  },
];
