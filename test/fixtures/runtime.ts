import * as acp from "@oh-my-pi/pi-utils/acp";
import { withTimeout } from "@oh-my-pi/pi-utils/async";
import { withFileLock } from "@oh-my-pi/pi-utils/file-lock";
import { matchesShakenText } from "@oh-my-pi/pi-utils/shake-text";
import { STANDARD_EFFORTS } from "@oh-my-pi/pi-catalog/effort";
import { collapseVariantId } from "@oh-my-pi/pi-catalog/compat/taxonomy";
import { setAcpRuntime } from "../../src/acp-client.ts";
import { setHostTimeout } from "../../src/utils.ts";
import { setUsageFileLock } from "../../src/usage.ts";
import { setShakeMatcher } from "../../src/reconcile.ts";
import { setModelCatalog } from "../../src/models.ts";

setAcpRuntime(acp);
setHostTimeout(withTimeout);
setUsageFileLock(withFileLock);
setShakeMatcher(matchesShakenText);
setModelCatalog(STANDARD_EFFORTS, collapseVariantId);
