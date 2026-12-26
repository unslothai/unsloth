// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { WallExample } from "@/features/create";

import afterglow from "./afterglow.webp";
import cake from "./cake.webp";
import cakeCaramel from "./cake-caramel.webp";
import cakeChocolate from "./cake-chocolate.webp";
import cakeLemon from "./cake-lemon.webp";
import cat from "./cat.webp";
import cloud from "./cloud.webp";
import crispy from "./crispy.webp";
import fisherman from "./fisherman.webp";
import fox from "./fox.webp";
import foxAutumn from "./fox-autumn.webp";
import foxScarf from "./fox-scarf.webp";
import foxWinter from "./fox-winter.webp";
import hello from "./hello.webp";
import house from "./house.webp";
import hummingbird from "./hummingbird.webp";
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
import yachtStorm from "./yacht-storm.webp";
import yachtSunset from "./yacht-sunset.webp";

/** What an empty gallery shows: pictures made with Gemini, mostly photographs, and the words that ask for them. */
export const IMAGE_EXAMPLES: readonly WallExample[] = [
  {
    id: "fox",
    name: "Fox in the forest",
    src: fox,
    size: [1152, 864],
    prompt:
      "Realistic wildlife photograph of a red fox sitting on a mossy log in a green summer forest, looking at the camera, soft morning light, telephoto lens, blurred background",
    style:
      "realistic wildlife photograph, soft morning light, telephoto lens, blurred background, natural colors",
    versions: [
      {
        src: foxWinter,
        change: "Make it winter, with fresh snow",
        prompt:
          "Realistic wildlife photograph of a red fox sitting on a snow-covered log in a winter forest, looking at the camera, light snow falling, telephoto lens, blurred background",
      },
      {
        src: foxAutumn,
        change: "Make it autumn, with fallen leaves",
        prompt:
          "Realistic wildlife photograph of a red fox sitting on a mossy log in an autumn forest of orange and gold, fallen leaves, looking at the camera, telephoto lens, blurred background",
      },
      {
        src: foxScarf,
        change: "Give the fox a red scarf",
        prompt:
          "Realistic wildlife photograph of a red fox wearing a small knitted red scarf, sitting on a mossy log in a green summer forest, looking at the camera, telephoto lens, blurred background",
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
    size: [864, 1152],
    prompt:
      "Realistic photograph of a single wild red poppy against a deep blue sky, seen from low in the grass, sunlight glowing through the thin petals",
    style:
      "realistic nature photograph from a low angle, sunlight shining through, deep blue sky, crisp detail",
  },
  {
    id: "cat",
    name: "Black cat",
    src: cat,
    size: [864, 1152],
    prompt:
      "Portrait photograph of a sleek black cat with bright amber eyes in front of a deep emerald velvet curtain, soft window light, shallow depth of field",
    style:
      "portrait photograph, deep emerald velvet backdrop, soft window light, shallow depth of field",
  },
  {
    id: "cake",
    name: "Strawberry chiffon cake",
    src: cake,
    size: [1152, 864],
    prompt:
      "Realistic food photograph of a tall fluffy vanilla chiffon cake with whipped cream and fresh strawberries, one slice cut to show the airy crumb, pale linen table, soft window light",
    style:
      "realistic food photograph, pale linen table, soft window light, mouthwatering detail",
    versions: [
      {
        src: cakeChocolate,
        change: "Make it chocolate, with ganache and cherries",
        prompt:
          "Realistic food photograph of a tall chocolate chiffon cake with glossy ganache dripping down the sides and fresh cherries on top, one slice cut, pale linen table, soft window light",
      },
      {
        src: cakeLemon,
        change: "Make it lemon, with blueberries",
        prompt:
          "Realistic food photograph of a tall lemon chiffon cake with shiny lemon glaze, blueberries and candied lemon slices on top, one slice cut, pale linen table, soft window light",
      },
      {
        src: cakeCaramel,
        change: "Make it coffee, with caramel and almonds",
        prompt:
          "Realistic food photograph of a tall coffee chiffon cake with whipped cream, salted caramel sauce and toasted almond flakes on top, one slice cut, pale linen table, soft window light",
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
    id: "hummingbird",
    name: "Hummingbird",
    src: hummingbird,
    size: [1024, 1024],
    prompt:
      "Realistic macro photograph of a hummingbird hovering at a red hibiscus flower, wings frozen mid-beat, iridescent green feathers, creamy blurred garden background",
    style:
      "realistic macro photograph, frozen motion, creamy blurred garden background",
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
      {
        src: yachtStorm,
        change: "Make it a stormy sea",
        prompt:
          "Realistic photograph of a classic sailing yacht with white sails leaning in the wind on a stormy sea, dark clouds, big waves and spray, forested cliffs behind",
      },
    ],
  },
  {
    id: "fisherman",
    name: "Fisherman on the pier",
    src: fisherman,
    size: [864, 1152],
    prompt:
      "Realistic portrait of an elderly fisherman with a white beard and a navy wool sweater on a foggy harbor pier, soft natural light, 85mm lens, honest skin texture",
    style:
      "realistic environmental portrait, soft natural light, fog, 85mm lens, honest skin texture",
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
