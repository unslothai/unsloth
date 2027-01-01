// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  BubbleChatIcon,
  BubbleChatSpark01Icon,
  FilterHorizontalIcon,
  TestTube01Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";

// Drop the last 2 paths (interior bubbles).
export const TestTubeOutlineIcon = TestTube01Icon.slice(
  0,
  3,
) as typeof TestTube01Icon;

// The dropped last path is the three typing dots.
export const AssistantIcon = BubbleChatSpark01Icon.slice(
  0,
  2,
) as typeof BubbleChatSpark01Icon;

// One filled path, strokeOpacity 0: stroke over fill doubles alpha at the rim of a translucent icon.
export const PinSolidIcon: IconSvgElement = [
  [
    "path",
    {
      d: "M12.046 6.894 L11.934 6.916 L11.740 6.931 L11.540 6.934 L11.293 6.927 L10.669 6.888 L9.424 6.784 L9.056 6.766 L8.801 6.765 L8.419 6.781 L8.038 6.819 L7.766 6.860 L7.405 6.934 L7.012 7.041 L6.764 7.123 L6.535 7.210 L6.153 7.379 L5.794 7.568 L5.575 7.698 L5.303 7.871 L5.139 7.983 L4.996 8.093 L4.864 8.209 L4.753 8.323 L4.632 8.467 L4.543 8.593 L4.455 8.738 L4.367 8.914 L4.290 9.096 L4.239 9.241 L4.191 9.409 L4.158 9.562 L4.136 9.729 L4.125 9.919 L4.128 10.064 L4.142 10.238 L4.165 10.404 L4.203 10.609 L4.275 10.935 L4.367 11.304 L4.490 11.722 L4.619 12.100 L4.764 12.475 L4.910 12.816 L5.096 13.211 L5.283 13.571 L5.468 13.900 L5.696 14.275 L5.921 14.617 L6.141 14.931 L6.405 15.282 L6.646 15.583 L6.892 15.871 L2.381 20.381 L2.306 20.467 L2.215 20.613 L2.155 20.774 L2.127 20.943 L2.132 21.114 L2.171 21.281 L2.242 21.438 L2.306 21.533 L2.381 21.619 L2.514 21.728 L2.613 21.785 L2.774 21.845 L2.943 21.873 L3.057 21.873 L3.226 21.845 L3.335 21.808 L3.486 21.728 L3.577 21.658 L8.129 17.108 L8.417 17.354 L8.718 17.595 L9.069 17.859 L9.382 18.079 L9.725 18.304 L10.100 18.532 L10.429 18.717 L10.789 18.904 L11.184 19.090 L11.525 19.236 L11.900 19.380 L12.312 19.520 L12.696 19.633 L13.065 19.725 L13.445 19.807 L13.651 19.843 L13.819 19.864 L13.996 19.874 L14.144 19.873 L14.310 19.860 L14.463 19.837 L14.632 19.799 L14.822 19.740 L15.009 19.668 L15.185 19.586 L15.353 19.492 L15.481 19.407 L15.611 19.306 L15.722 19.206 L15.845 19.077 L15.953 18.947 L16.077 18.776 L16.214 18.567 L16.375 18.307 L16.501 18.083 L16.682 17.718 L16.843 17.329 L16.969 16.953 L17.034 16.719 L17.093 16.464 L17.144 16.191 L17.193 15.825 L17.216 15.551 L17.228 15.165 L17.225 14.908 L17.205 14.538 L17.092 13.317 L17.050 12.707 L17.043 12.466 L17.046 12.215 L17.063 12.049 L17.084 11.962 L17.147 11.884 L17.267 11.780 L17.423 11.668 L17.634 11.534 L18.134 11.244 L20.351 10.002 L20.562 9.874 L20.746 9.752 L21.011 9.551 L21.191 9.386 L21.337 9.225 L21.487 9.021 L21.590 8.844 L21.685 8.639 L21.773 8.387 L21.829 8.164 L21.864 7.938 L21.875 7.743 L21.870 7.568 L21.847 7.358 L21.809 7.160 L21.746 6.923 L21.666 6.678 L21.551 6.356 L21.417 6.018 L21.277 5.711 L21.185 5.529 L21.021 5.237 L20.915 5.065 L20.728 4.789 L20.609 4.626 L20.401 4.368 L20.269 4.216 L20.042 3.975 L19.897 3.835 L19.651 3.614 L19.495 3.486 L19.231 3.285 L19.065 3.170 L18.783 2.991 L18.608 2.889 L18.311 2.733 L18.126 2.646 L17.814 2.514 L17.633 2.445 L17.267 2.316 L17.014 2.236 L16.775 2.177 L16.548 2.140 L16.404 2.128 L16.257 2.125 L16.108 2.132 L15.987 2.145 L15.736 2.193 L15.590 2.234 L15.441 2.284 L15.203 2.386 L14.979 2.513 L14.775 2.663 L14.673 2.752 L14.556 2.868 L14.434 3.006 L14.302 3.176 L14.169 3.371 L14.038 3.581 L13.833 3.937 L12.726 5.918 L12.446 6.396 L12.317 6.594 L12.211 6.737 L12.116 6.842Z",
      fill: "currentColor",
      strokeOpacity: "0",
      key: "0",
    },
  ],
];

export const MessageCircleIcon = BubbleChatIcon.slice(
  0,
  1,
) as typeof BubbleChatIcon;

export const BubbleChatAddIcon: IconSvgElement = [
  [
    "path",
    {
      d: "M14.778 2.915A9.5 9.5 0 0 0 12 2.5C6.75329 2.5 2.5 6.75329 2.5 12C2.5 13.3377 2.66372 14.5604 3.1189 15.6954C3.81756 17.4374 3.68195 18.9241 2.5 20.5C3.86146 21.1644 5.86811 21.1419 7 20.0725C8.45323 20.9748 10.1636 21.5 12 21.5A9.5 9.5 0 0 0 21.085 9.222",
      stroke: "currentColor",
      strokeLinecap: "round",
      strokeLinejoin: "round",
      strokeWidth: "1.5",
      key: "0",
    },
  ],
  [
    "path",
    {
      d: "M15 5.5H22M18.5 2V9",
      stroke: "currentColor",
      strokeLinecap: "round",
      strokeLinejoin: "round",
      strokeWidth: "1.5",
      key: "1",
    },
  ],
];

export const FilterHorizontalCircleIcon: IconSvgElement = [
  ...FilterHorizontalIcon.slice(0, 4),
  [
    "circle",
    {
      cx: "9",
      cy: "7",
      r: "3",
      stroke: "currentColor",
      strokeWidth: "1.5",
      key: "4",
    },
  ],
  [
    "circle",
    {
      cx: "15",
      cy: "17",
      r: "3",
      stroke: "currentColor",
      strokeWidth: "1.5",
      key: "5",
    },
  ],
];

export const StarPointedIcon: IconSvgElement = [
  [
    "path",
    {
      d: "M11.525 2.295a.53.53 0 0 1 .95 0l2.31 4.679a2.123 2.123 0 0 0 1.595 1.16l5.166.756a.53.53 0 0 1 .294.904l-3.736 3.638a2.123 2.123 0 0 0-.611 1.878l.882 5.14a.53.53 0 0 1-.771.56l-4.618-2.428a2.122 2.122 0 0 0-1.973 0L6.396 21.01a.53.53 0 0 1-.77-.56l.881-5.139a2.122 2.122 0 0 0-.611-1.879L2.16 9.795a.53.53 0 0 1 .294-.906l5.165-.755a2.122 2.122 0 0 0 1.597-1.16z",
      stroke: "currentColor",
      strokeLinecap: "round",
      strokeLinejoin: "round",
      strokeWidth: "1.5",
      key: "0",
    },
  ],
];

const speechStroke = {
  stroke: "currentColor",
  strokeLinecap: "round",
  strokeLinejoin: "round",
  strokeWidth: "1.5",
} as const;

// ai-speech without its sparkle, with the last two bars lengthened into that space.
export const AiSpeechIcon: IconSvgElement = [
  ["path", { d: "M12 7V17", ...speechStroke, key: "0" }],
  ["path", { d: "M16 5L16 21", ...speechStroke, key: "1" }],
  ["path", { d: "M20 11L20 15", ...speechStroke, key: "2" }],
  ["path", { d: "M8 3V21", ...speechStroke, key: "3" }],
  ["path", { d: "M4 9V15", ...speechStroke, key: "4" }],
];

export const UserVoiceIcon: IconSvgElement = [
  ["circle", { cx: "9", cy: "7.5", r: "3.75", ...speechStroke, key: "0" }],
  [
    "path",
    {
      d: "M2.5 18.25C2.5 15.75 5.25 14.5 9 14.5C12.75 14.5 15.5 15.75 15.5 18.25C15.5 19.75 14.5 20.5 13 20.5H5C3.5 20.5 2.5 19.75 2.5 18.25Z",
      ...speechStroke,
      key: "1",
    },
  ],
  ["path", { d: "M16 5.25C16.9 6.6 16.9 8.4 16 9.75", ...speechStroke, key: "2" }],
  ["path", { d: "M19 3C21.3 5.7 21.3 9.3 19 12", ...speechStroke, key: "3" }],
];

export const VoiceIsolatorIcon: IconSvgElement = [
  [
    "path",
    {
      d: "M2.5 8.19C2.6 6.09 2.92 4.78 3.85 3.85C4.78 2.92 6.09 2.6 8.19 2.5M21.5 8.19C21.4 6.09 21.08 4.78 20.15 3.85C19.22 2.92 17.91 2.6 15.81 2.5M15.81 21.5C17.91 21.4 19.22 21.08 20.15 20.15C21.08 19.22 21.4 17.91 21.5 15.81M8.19 21.5C6.09 21.4 4.78 21.08 3.85 20.15C2.92 19.22 2.6 17.91 2.5 15.81",
      ...speechStroke,
      key: "0",
    },
  ],
  ["path", { d: "M8 11.25V12.75", ...speechStroke, key: "1" }],
  ["path", { d: "M11.5 9.5C12.4 11 12.4 13 11.5 14.5", ...speechStroke, key: "2" }],
  ["path", { d: "M14.75 7.25C16.75 10 16.75 14 14.75 16.75", ...speechStroke, key: "3" }],
];

/** Colours go in `style` because HugeiconsIcon overwrites child stroke attributes. */
export function withNoticeDot(icon: IconSvgElement): IconSvgElement {
  return [
    ...icon,
    [
      "circle",
      {
        cx: "19",
        cy: "5",
        r: "3.75",
        key: "notice-dot",
        style: {
          fill: "var(--primary)",
          stroke: "var(--icon-dot-ring, var(--sidebar))",
          strokeWidth: 2.5,
          paintOrder: "stroke",
        },
      },
    ],
  ] as unknown as IconSvgElement;
}

export const SpeedMeterIcon: IconSvgElement = [
  [
    "path",
    {
      d: "M4.929 19.571A10 10 0 0 1 16.226 3.437",
      stroke: "currentColor",
      strokeLinecap: "round",
      strokeWidth: "1.5",
      key: "0",
    },
  ],
  [
    "path",
    {
      d: "M21.063 8.274A10 10 0 0 1 19.071 19.571",
      stroke: "currentColor",
      strokeLinecap: "round",
      strokeWidth: "1.5",
      key: "1",
    },
  ],
  [
    "circle",
    {
      cx: "12",
      cy: "12.5",
      r: "2.25",
      stroke: "currentColor",
      strokeWidth: "1.5",
      key: "2",
    },
  ],
  [
    "path",
    {
      d: "M13.59 10.91L18.01 6.49",
      stroke: "currentColor",
      strokeLinecap: "round",
      strokeWidth: "1.5",
      key: "3",
    },
  ],
];

// FileSearchIcon scaled 1.1x about the centre to match the square menu glyphs.
export const FileSearchIcon: IconSvgElement = [
  [
    "path",
    {
      d: "M13.65 16.95L15.3 18.6M14.2 14.75C14.2 16.2688 12.9688 17.5 11.45 17.5C9.9312 17.5 8.7 16.2688 8.7 14.75C8.7 13.2312 9.9312 12 11.45 12C12.9688 12 14.2 13.2312 14.2 14.75Z",
      stroke: "currentColor",
      strokeLinecap: "round",
      strokeLinejoin: "round",
      strokeWidth: "1.5",
      key: "0",
    },
  ],
  [
    "path",
    {
      d: "M13.1 1.55V2.1C13.1 5.2113 13.1 6.7669 14.0666 7.7335C15.0331 8.7 16.5888 8.7 19.7 8.7H20.25M20.8 10.5226V14.2C20.8 18.3483 20.8 20.4226 19.5112 21.7112C18.2226 23 16.1483 23 12 23C7.8516 23 5.7775 23 4.4887 21.7112C3.2 20.4226 3.2 18.3483 3.2 14.2V9.2014C3.2 5.6319 3.2 3.8471 4.1747 2.6383C4.3716 2.394 4.594 2.1716 4.8383 1.9747C6.0471 1 7.8319 1 11.4014 1C12.1775 1 12.5655 1 12.9209 1.1254C12.9948 1.1515 13.0672 1.1815 13.138 1.2153C13.478 1.3779 13.7523 1.6523 14.3011 2.2011L19.5112 7.4113C20.1472 8.0471 20.465 8.3651 20.6326 8.7694C20.8 9.1737 20.8 9.6233 20.8 10.5226Z",
      stroke: "currentColor",
      strokeLinecap: "round",
      strokeLinejoin: "round",
      strokeWidth: "1.5",
      key: "1",
    },
  ],
];

export const SiteInfoIcon: IconSvgElement = [
  [
    "path",
    {
      d: "M12.325 7.125H19.625M4.375 16.875H11.675",
      stroke: "currentColor",
      strokeLinecap: "round",
      strokeWidth: "1.5",
      key: "0",
    },
  ],
  [
    "circle",
    {
      cx: "5.975",
      cy: "7.125",
      r: "2.6",
      stroke: "currentColor",
      strokeWidth: "1.5",
      key: "1",
    },
  ],
  [
    "circle",
    {
      cx: "18.025",
      cy: "16.875",
      r: "2.6",
      stroke: "currentColor",
      strokeWidth: "1.5",
      key: "2",
    },
  ],
];

export const ShieldCheckIcon: IconSvgElement = [
  [
    "path",
    {
      d: "M20.9922 11.1833V8.28029C20.9922 6.64029 20.9922 5.82028 20.5881 5.28529C20.184 4.75029 19.2703 4.49056 17.4429 3.9711C16.1944 3.6162 15.0938 3.18863 14.2145 2.79829C13.0156 2.2661 12.4161 2 11.9922 2C11.5682 2 10.9688 2.2661 9.7699 2.79829C8.89057 3.18863 7.79002 3.61619 6.54152 3.9711C4.71411 4.49056 3.80041 4.75029 3.3963 5.28529C2.99219 5.82028 2.99219 6.64029 2.99219 8.28029V11.1833C2.99219 16.8085 8.05496 20.1835 10.5861 21.5194C11.1932 21.8398 11.4968 22 11.9922 22C12.4876 22 12.7911 21.8398 13.3982 21.5194C15.9294 20.1835 20.9922 16.8085 20.9922 11.1833Z",
      stroke: "currentColor",
      strokeLinecap: "round",
      strokeWidth: "1.5",
      key: "0",
    },
  ],
  [
    "path",
    {
      d: "M8.15 12.3L10.075 14.225L15.85 8.175",
      stroke: "currentColor",
      strokeLinecap: "round",
      strokeLinejoin: "round",
      strokeWidth: "1.5",
      key: "1",
    },
  ],
];

// 4.1.1 drawings; 4.4.0 redrew them.
export const AiImageIcon: IconSvgElement = [
  [
    "circle",
    {
      cx: "7",
      cy: "8",
      r: "1.5",
      stroke: "currentColor",
      strokeLinecap: "round",
      strokeLinejoin: "round",
      strokeWidth: "1.5",
      key: "0",
    },
  ],
  [
    "path",
    {
      d: "M20.9977 11C21 11.4701 21 11.9693 21 12.5C21 16.9783 21 19.2175 19.6088 20.6088C18.2175 22 15.9783 22 11.5 22C7.02166 22 4.78249 22 3.39124 20.6088C2 19.2175 2 16.9783 2 12.5C2 8.02166 2 5.78249 3.39124 4.39124C4.78249 3 7.02166 3 11.5 3C12.0307 3 12.5299 3 13 3.00231",
      stroke: "currentColor",
      strokeLinecap: "round",
      strokeWidth: "1.5",
      key: "1",
    },
  ],
  [
    "path",
    {
      d: "M18.5 2L18.7579 2.69703C19.0961 3.61102 19.2652 4.06802 19.5986 4.40139C19.932 4.73477 20.389 4.90387 21.303 5.24208L22 5.5L21.303 5.75792C20.389 6.09613 19.932 6.26524 19.5986 6.59861C19.2652 6.93198 19.0961 7.38898 18.7579 8.30297L18.5 9L18.2421 8.30297C17.9039 7.38898 17.7348 6.93198 17.4014 6.59861C17.068 6.26524 16.611 6.09613 15.697 5.75792L15 5.5L15.697 5.24208C16.611 4.90387 17.068 4.73477 17.4014 4.40139C17.7348 4.06802 17.9039 3.61102 18.2421 2.69703L18.5 2Z",
      stroke: "currentColor",
      strokeLinejoin: "round",
      strokeWidth: "1.5",
      key: "2",
    },
  ],
  [
    "path",
    {
      d: "M4.5 21.4999C8.87246 16.275 13.7741 9.384 20.9975 14.0424",
      stroke: "currentColor",
      strokeWidth: "1.5",
      key: "3",
    },
  ],
];
export const AiSecurity03Icon: IconSvgElement = [
  [
    "path",
    {
      d: "M11.6769 8.67348C11.8274 8.43697 12.1726 8.43697 12.3231 8.67348L12.7586 9.35767C13.2401 10.1143 13.8818 10.756 14.6384 11.2375L15.3226 11.6729C15.5591 11.8235 15.5591 12.1687 15.3226 12.3192L14.6384 12.7547C13.8818 13.2362 13.2401 13.8779 12.7586 14.6345L12.3231 15.3187C12.1726 15.5552 11.8274 15.5552 11.6769 15.3187L11.2414 14.6345C10.7599 13.8779 10.1182 13.2362 9.36157 12.7547L8.67738 12.3192C8.44087 12.1687 8.44087 11.8235 8.67738 11.6729L9.36157 11.2375C10.1182 10.756 10.7599 10.1143 11.2414 9.35767L11.6769 8.67348Z",
      stroke: "currentColor",
      strokeLinejoin: "round",
      strokeWidth: "1.5",
      key: "0",
    },
  ],
  [
    "path",
    {
      d: "M3.9068 5.28387C6.87149 5.4984 8.78311 2.49713 12.0262 2.49713C15.2208 2.43341 16.784 5.32395 20.059 5.32395C21.8147 14.2606 18.1622 19.8743 12.053 21.4961C6.38992 20.15 2.13481 14.4788 3.9068 5.28387Z",
      stroke: "currentColor",
      strokeLinejoin: "round",
      strokeWidth: "1.5",
      key: "1",
    },
  ],
];
export const Album02Icon: IconSvgElement = [
  [
    "path",
    {
      d: "M6 17.9745C6.1287 19.2829 6.41956 20.1636 7.07691 20.8209C8.25596 22 10.1536 22 13.9489 22C17.7442 22 19.6419 22 20.8209 20.8209C22 19.6419 22 17.7442 22 13.9489C22 10.1536 22 8.25596 20.8209 7.07691C20.1636 6.41956 19.2829 6.1287 17.9745 6",
      stroke: "currentColor",
      strokeWidth: "1.5",
      key: "0",
    },
  ],
  [
    "path",
    {
      d: "M2 10C2 6.22876 2 4.34315 3.17157 3.17157C4.34315 2 6.22876 2 10 2C13.7712 2 15.6569 2 16.8284 3.17157C18 4.34315 18 6.22876 18 10C18 13.7712 18 15.6569 16.8284 16.8284C15.6569 18 13.7712 18 10 18C6.22876 18 4.34315 18 3.17157 16.8284C2 15.6569 2 13.7712 2 10Z",
      stroke: "currentColor",
      strokeWidth: "1.5",
      key: "1",
    },
  ],
  [
    "path",
    {
      d: "M2 11.1185C2.61902 11.0398 3.24484 11.001 3.87171 11.0023C6.52365 10.9533 9.11064 11.6763 11.1711 13.0424C13.082 14.3094 14.4247 16.053 15 18",
      stroke: "currentColor",
      strokeLinejoin: "round",
      strokeWidth: "1.5",
      key: "2",
    },
  ],
  [
    "path",
    {
      d: "M13.125 7H13M13.25 7C13.25 7.13807 13.1381 7.25 13 7.25C12.8619 7.25 12.75 7.13807 12.75 7C12.75 6.86193 12.8619 6.75 13 6.75C13.1381 6.75 13.25 6.86193 13.25 7Z",
      stroke: "currentColor",
      strokeLinecap: "round",
      strokeWidth: "1.5",
      key: "3",
    },
  ],
];

export {
  Bookmark01Icon as BookmarkIcon,
  ChipIcon,
  HandIcon,
  ImagesIcon,
  Settings01Icon,
  SheetIcon,
  TrashIcon,
} from "@hugeicons/core-free-icons";

const wrapStroke = {
  stroke: "currentColor",
  strokeLinecap: "round",
  strokeLinejoin: "round",
  strokeWidth: "1.5",
} as const;

// Traced from Hugeicons line-wrap (MIT) until core-free-icons ships them; not in 4.4.0.
export const LineWrapIcon: IconSvgElement = [
  ["path", { d: "M5 3V21", ...wrapStroke, key: "0" }],
  ["path", { d: "M9 12H20", ...wrapStroke, key: "1" }],
  [
    "path",
    {
      d: "M15 7.5C15 7.5 20 10.81 20 12C20 13.19 15 16.5 15 16.5",
      ...wrapStroke,
      key: "2",
    },
  ],
];

export const LineWrapDisableIcon: IconSvgElement = [
  ["path", { d: "M20 3V21", ...wrapStroke, key: "0" }],
  [
    "path",
    {
      d: "M9.5 8H13.5C15.433 8 17 9.567 17 11.5C17 13.433 15.433 15 13.5 15H4",
      ...wrapStroke,
      key: "1",
    },
  ],
  [
    "path",
    {
      d: "M7.5 11.5C7.5 11.5 4 14.08 4 15C4 15.92 7.5 18.5 7.5 18.5",
      ...wrapStroke,
      key: "2",
    },
  ],
];

export const PersonalizationIcon: IconSvgElement = [
  ["circle", { cx: "12", cy: "12", r: "9.25", ...speechStroke, key: "0" }],
  [
    "path",
    {
      d: "M8.75 14.25C10.75 16.5 14.25 16.25 15.75 12.75",
      ...speechStroke,
      key: "1",
    },
  ],
  [
    "circle",
    {
      cx: "9",
      cy: "10",
      r: "0.6",
      fill: "currentColor",
      ...speechStroke,
      key: "2",
    },
  ],
];

export const UsageIcon: IconSvgElement = [
  "M6 13V19",
  "M12 5V19",
  "M18 10V19",
].map((d) => [
  "path",
  {
    d,
    stroke: "currentColor",
    strokeLinecap: "round",
    strokeWidth: "1.5",
    key: d,
  },
]);
