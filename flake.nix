{
  description = "Unlimited-OCR-2 for Intel Arc A380";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/0bb8272318b4ca41bf0edc6224df3e3e3046b70d";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      oclocLib = "${pkgs.intel-compute-runtime}/lib/libocloc.so";
      nativeBuildInputs = with pkgs; [ cmake ninja pkg-config ];
      buildInputs = with pkgs; [
        opencl-headers
        ocl-icd
        level-zero
        intel-compute-runtime
        nlohmann_json
        pcre2
        mupdf
        curl
        libzip
        httplib
        openssl
      ];
      ucorXeWeb = pkgs.buildNpmPackage {
        pname = "ucor-xe-web";
        version = "0.1.0";
        src = pkgs.lib.cleanSourceWith {
          src = ./web;
          filter = path: _: !(builtins.elem (baseNameOf path) [ "node_modules" "build" ".svelte-kit" ]);
        };
        npmDepsHash = "sha256-8IgSvSyeDK90UhWvHxkD0AA9KSU8xFAPFt43HO3KtyI=";
        installPhase = ''
          runHook preInstall
          mkdir -p "$out"
          cp -R build/. "$out/"
          runHook postInstall
        '';
      };
    in
    {
      packages.${system} = {
        web = ucorXeWeb;
        default = pkgs.gccStdenv.mkDerivation {
          pname = "ucor-xe";
          version = "0.1.0";
          src = self;
          strictDeps = true;
          inherit nativeBuildInputs buildInputs;
          cmakeFlags = [
            "-DUCOR_XE_OCLOC_LIB=${oclocLib}"
            "-DUCOR_XE_WEB_BUILD_DIR=${ucorXeWeb}"
            "-DUCOR_XE_REQUIRE_WEB_UI=ON"
          ];
          meta.mainProgram = "ucor-xe";
        };
      };

      devShells.${system}.default = (pkgs.mkShell.override { stdenv = pkgs.gccStdenv; }) {
        nativeBuildInputs = nativeBuildInputs ++ [ pkgs.nodejs ];
        inherit buildInputs;
        UCOR_XE_OCLOC_LIB = oclocLib;
      };
    };
}
