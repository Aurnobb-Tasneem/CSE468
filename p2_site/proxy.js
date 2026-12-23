// Private link: /?key=ACCESS_KEY sets a cookie; everything else, images included, needs that cookie.
import { NextResponse } from "next/server";

export function proxy(req) {
  const key = process.env.ACCESS_KEY;
  if (!key) return new NextResponse("ACCESS_KEY is not set on the server.", { status: 503 });
  if (req.nextUrl.searchParams.get("key") === key) {
    const res = NextResponse.redirect(new URL("/", req.url));
    res.cookies.set("p2_key", key, {
      httpOnly: true, sameSite: "lax", secure: req.nextUrl.protocol === "https:", maxAge: 60 * 60 * 24 * 30,
    });
    return res;
  }
  if (req.cookies.get("p2_key")?.value === key) return NextResponse.next();
  return new NextResponse("Please open the full private link you were sent.", { status: 401 });
}
