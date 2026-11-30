"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
exports.modelOptions = modelOptions;
exports.resolveSelection = resolveSelection;
/** Catalogue UI policy; independent of the LM Studio SDK. */
function modelOptions(ids) {
    return [{ value: 'auto', displayName: 'Automatic (one configured model only)' },
        ...ids.map(id => ({ value: 'id:' + id, displayName: id }))];
}
/** Preserve the old text field as an explicit manual override. The runtime
 *  client checks the resulting ID against the live catalogue on every request.
 *  Do not silently fall back to a different model for an invalid selection. */
function resolveSelection(choice, manual) {
    if (manual.trim())
        return manual.trim();
    if (choice === 'auto')
        return '';
    if (choice.startsWith('id:') && choice.length > 3 && choice.slice(3).trim() === choice.slice(3))
        return choice.slice(3);
    throw new Error('Invalid Colibri model selection; select a model or enter its exact ID.');
}
