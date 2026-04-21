{
  description = "sapience development environment";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    rust-overlay.url = "github:oxalica/rust-overlay";
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
      rust-overlay,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        overlays = [(import rust-overlay)];
        pkgs = import nixpkgs {
          inherit overlays system;
        };
        rustToolchain = pkgs.rust-bin.stable.latest.default.override {
          extensions = ["clippy" "rustfmt"];
        };
      in
      {
        devShells.default = pkgs.mkShell {
          packages = [
            rustToolchain
            pkgs.cargo-deny
            pkgs.just
            pkgs.openssl
            pkgs.pkg-config
          ];

          shellHook = ''
            echo "Entered sapience dev shell"
            echo "Available commands: just fmt | just clippy | just test | just deny"
          '';
        };
      }
    );
}
