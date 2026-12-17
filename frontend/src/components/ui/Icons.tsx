import type { ReactNode, SVGProps } from "react";

export type IconProps = SVGProps<SVGSVGElement>;


//  * Create a reusable SVG icon component from SVG elements.
const createIcon = (paths: ReactNode) =>
  function Icon(props: IconProps) {
    /** Render the SVG icon with customizable properties. */
    return (
      <svg
        width={18}
        height={18}
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth={1.8}
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
        {...props}
      >
        {paths}
      </svg>
    );
  };

export const Cap = createIcon(
  <>
    <path d="M2 9l10-5 10 5-10 5L2 9z" />
    <path d="M6 11.5V16c0 1.5 3 3 6 3s6-1.5 6-3v-4.5" />
    <path d="M22 9v6" />
  </>,
);

export const Folder = createIcon(
  <path d="M3 7a2 2 0 012-2h4l2 2h8a2 2 0 012 2v8a2 2 0 01-2 2H5a2 2 0 01-2-2V7z" />,
);

export const Chat = createIcon(
  <path d="M21 12a8 8 0 01-11.6 7.1L4 20l1-4.6A8 8 0 1121 12z" />,
);

export const Clip = createIcon(
  <path d="M21 11.5l-8.5 8.5a5 5 0 01-7-7L14 4.5a3.3 3.3 0 014.7 4.7L10.2 17.7a1.7 1.7 0 01-2.4-2.4L15 8.2" />,
);

export const Mic = createIcon(
  <>
    <rect x="9" y="3" width="6" height="12" rx="3" />
    <path d="M5 11a7 7 0 0014 0M12 18v3" />
  </>,
);

export const Arrow = createIcon(
  <path d="M5 12h14M13 6l6 6-6 6" />,
);

export const Plus = createIcon(
  <path d="M12 5v14M5 12h14" />,
);

export const Search = createIcon(
  <>
    <circle cx="11" cy="11" r="6" />
    <path d="M20 20l-4-4" />
  </>,
);

export const Sliders = createIcon(
  <>
    <path d="M4 7h9M17 7h3M4 17h3M11 17h9" />
    <circle cx="15" cy="7" r="2" />
    <circle cx="9" cy="17" r="2" />
  </>,
);